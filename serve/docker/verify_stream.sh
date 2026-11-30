#!/usr/bin/env bash
# Streaming verification, run on the GPU box against a live vox-serve.
#
#   ./verify_stream.sh [base_url]
#   VOICES="pinkie" VOX_API_KEYS=<key> ./verify_stream.sh http://localhost:8080
#
# Companion to docker/verify.sh, which covers the buffered endpoint. This one
# asks only what streaming introduced: whether audio starts earlier, whether the
# model's output is unchanged, and whether wav and flac still buffer.
#
# It uses a different utterance from verify.sh, so do not compare timings
# across the two scripts.
set -uo pipefail

BASE="${1:-http://127.0.0.1:8080}"
ENV_FILE="$(dirname "$0")/../.env"
# The env file is the convenient path; the variable is the one that works when
# the script is run from a build context that has no .env in it.
KEY="${VOX_API_KEYS:-$(grep -E '^VOX_API_KEYS=' "$ENV_FILE" 2>/dev/null | cut -d= -f2-)}"
KEY="${KEY%%,*}"
# VOICES defaults to the Pinkie set; override it for any other bundle.
read -r -a VOICE_LIST <<< "${VOICES:-pinkie}"
VOICE="${VOICE_LIST[0]}"
AUTH=(-H "Authorization: Bearer ${KEY}")
JSON=(-H 'Content-Type: application/json')
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

pass=0; fail=0
ok()   { echo "  PASS  $*"; pass=$((pass+1)); }
bad()  { echo "  FAIL  $*"; fail=$((fail+1)); }
check() { if [ "$1" = 0 ]; then ok "$2"; else bad "$2"; fi; }

say() {  # say <json-body> <outfile> -> prints "ttfb total"
  curl -sS -N -X POST "$BASE/v1/audio/speech" "${AUTH[@]}" "${JSON[@]}" \
    -d "$1" -o "$2" -w '%{time_starttransfer} %{time_total}'
}

TWO_FRAGMENT='Master, the kitchen lights are now on.'
ONE_FRAGMENT='The kitchen lights are now on'

echo "== latency: streamed vs buffered =========================================="
# Discard the first request: it is not representative even after warmup.
say "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$VOICE\"}" /dev/null >/dev/null

for i in 1 2 3; do
  read -r s_ttfb s_total <<<"$(say "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$VOICE\"}" /dev/null)"
  read -r b_ttfb b_total <<<"$(say "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$VOICE\",\"stream\":false}" /dev/null)"
  printf '  run %d  streamed ttfb=%ss total=%ss | buffered ttfb=%ss total=%ss\n' \
    "$i" "$s_ttfb" "$s_total" "$b_ttfb" "$b_total"
done

echo "== single-fragment bit-parity: streaming must not change the model ========"
say "{\"input\":\"$ONE_FRAGMENT\",\"voice\":\"$VOICE\",\"seed\":1337,\"response_format\":\"pcm\"}" \
  "$WORK/one_stream.pcm" >/dev/null
say "{\"input\":\"$ONE_FRAGMENT\",\"voice\":\"$VOICE\",\"seed\":1337,\"response_format\":\"pcm\",\"stream\":false}" \
  "$WORK/one_buffered.pcm" >/dev/null
cmp -s "$WORK/one_stream.pcm" "$WORK/one_buffered.pcm"
check $? "single-fragment streamed == buffered at seed 1337"

echo "== multi-fragment determinism ============================================="
for n in a b; do
  say "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$VOICE\",\"seed\":1337,\"response_format\":\"pcm\"}" \
    "$WORK/multi_$n.pcm" >/dev/null
done
cmp -s "$WORK/multi_a.pcm" "$WORK/multi_b.pcm"
check $? "streamed twice at seed 1337 is reproducible"

# Expected to differ: return_fragment forces split_bucket=False, so fragments
# are decoded in reading order rather than sorted by length, and the seeded RNG
# is consumed in a different order. docs/serving.md says the same.
say "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$VOICE\",\"seed\":1337,\"response_format\":\"pcm\",\"stream\":false}" \
  "$WORK/multi_buffered.pcm" >/dev/null
if cmp -s "$WORK/multi_a.pcm" "$WORK/multi_buffered.pcm"; then
  echo "  NOTE  multi-fragment streamed == buffered (expected to differ; harmless)"
else
  ok "multi-fragment streamed != buffered, as documented"
fi

echo "== formats ================================================================"
for fmt in mp3 opus aac pcm; do
  hdr="$(curl -sS -N -D - -o "$WORK/out.$fmt" -X POST "$BASE/v1/audio/speech" \
    "${AUTH[@]}" "${JSON[@]}" \
    -d "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$VOICE\",\"response_format\":\"$fmt\"}")"
  if grep -qi '^content-length:' <<<"$hdr"; then
    bad "$fmt streamed (unexpected Content-Length)"
  elif [ -s "$WORK/out.$fmt" ]; then
    ok "$fmt streamed, $(wc -c <"$WORK/out.$fmt") bytes, no Content-Length"
  else
    bad "$fmt streamed but empty"
  fi
  if [ "$fmt" != pcm ]; then
    ffprobe -v error -show_entries stream=codec_name -of default=nw=1:nk=1 \
      "$WORK/out.$fmt" >/dev/null 2>&1
    check $? "$fmt decodes"
  fi
done

for fmt in wav flac; do
  hdr="$(curl -sS -D - -o "$WORK/out.$fmt" -X POST "$BASE/v1/audio/speech" \
    "${AUTH[@]}" "${JSON[@]}" \
    -d "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$VOICE\",\"response_format\":\"$fmt\"}")"
  grep -qi '^content-length:' <<<"$hdr"
  check $? "$fmt buffered, keeps Content-Length"
done

echo "== voices ================================================================="
for voice in "${VOICE_LIST[@]}"; do
  code="$(curl -sS -N -o "$WORK/v_$voice.mp3" -w '%{http_code}' \
    -X POST "$BASE/v1/audio/speech" "${AUTH[@]}" "${JSON[@]}" \
    -d "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$voice\"}")"
  if [ "$code" = 200 ] && [ -s "$WORK/v_$voice.mp3" ]; then
    ok "$voice streams ($(wc -c <"$WORK/v_$voice.mp3") bytes)"
  else
    bad "$voice returned $code"
  fi
done

echo "== hang-up mid-stream ====================================================="
curl -sS -N -m 0.35 -o /dev/null -X POST "$BASE/v1/audio/speech" \
  "${AUTH[@]}" "${JSON[@]}" \
  -d "{\"input\":\"$TWO_FRAGMENT $TWO_FRAGMENT\",\"voice\":\"$VOICE\"}" >/dev/null 2>&1
# The next request must be served promptly rather than queued behind the
# abandoned synthesis.
read -r _ after_total <<<"$(say "{\"input\":\"$TWO_FRAGMENT\",\"voice\":\"$VOICE\"}" /dev/null)"
echo "  next request after a hang-up took ${after_total}s"

echo "== health ================================================================="
curl -sS "$BASE/health" | tee "$WORK/health.json"; echo
grep -q '"last_first_chunk_s": *[0-9]' "$WORK/health.json"
check $? "/health reports last_first_chunk_s"

echo
echo "== $pass passed, $fail failed =============================================="
[ "$fail" -eq 0 ]
