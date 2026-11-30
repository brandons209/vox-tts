#!/usr/bin/env bash
# Deployment verification for a running vox-serve container.
#
#   ./verify.sh http://localhost:8080 <api-key>
#   VOICES="pinkie pinkie_happy" ./verify.sh http://localhost:8080 <api-key>
#
# Checks latency, every voice, every response format, and the failure paths.
# Streaming latency and streamed-versus-buffered parity are in verify_stream.sh.
#
# VOICES defaults to the Pinkie set; override it for any other bundle. The
# first name listed is the one the single-voice checks use.
#
# SIBLING is a bundle this server can retarget to. Leave it empty to skip the
# retarget checks on a server holding only one bundle. FOREIGN is a bundle it
# cannot retarget to, used only for the refusal checks; leave it empty to skip
# those, which is the default: one engine serves every bundle.
#
# MAX_INPUT_CHARS must match the server's cap (default 1000).

set -uo pipefail
BASE="${1:-http://localhost:8080}"
KEY="${2:-}"
OUT="${OUT_DIR:-/tmp/vox-verify}"
read -r -a VOICE_LIST <<< "${VOICES:-pinkie}"
VOICE="${VOICE_LIST[0]}"
SIBLING="${SIBLING-fluttershy_idx_v1}"
FOREIGN="${FOREIGN-}"
# The server's VOX_MAX_INPUT_CHARS; the over-long check sends one more.
MAX_INPUT_CHARS="${MAX_INPUT_CHARS:-1000}"
# Taken from the server rather than assumed, so this works against any engine.
RATE="${RATE:-$(curl -s -o /dev/null -D - -X POST "$BASE/v1/audio/speech" \
  -H "Authorization: Bearer ${KEY}" -H "Content-Type: application/json" \
  -d "{\"input\":\"Rate.\",\"voice\":\"$VOICE\",\"response_format\":\"pcm\"}" \
  | grep -i "^x-vox-sample-rate:" | tr -d "\r" | cut -d" " -f2)}"
AUTH=(-H "Authorization: Bearer ${KEY}")
JSON=(-H "Content-Type: application/json")
mkdir -p "$OUT"
pass=0 fail=0

ok()   { echo "  PASS  $1"; pass=$((pass + 1)); }
bad()  { echo "  FAIL  $1"; fail=$((fail + 1)); }
check() { [ "$2" = "$3" ] && ok "$1 ($2)" || bad "$1 (got $2, want $3)"; }

speak() { # body -> file; echoes the http status
  curl -s -o "$2" -w "%{http_code}" -X POST "$BASE/v1/audio/speech" \
    "${AUTH[@]}" "${JSON[@]}" -d "$1"
}

echo "== $BASE  voice=$VOICE  sample rate=${RATE:-unknown}"
echo "== health and catalog"
check "health 200" "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/health")" "200"
check "models 200" "$(curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" "$BASE/v1/models")" "200"
curl -s "${AUTH[@]}" "$BASE/v1/models" | python3 -c '
import json, sys
for m in json.load(sys.stdin)["data"]:
    print("        {:14s} loaded={:5s} voices={}".format(m["id"], str(m["loaded"]), m["voices"]))
'

echo "== latency (2-sentence HA-style utterance)"
TEXT="Master, the kitchen lights are now on. The front door is locked."
for i in 1 2 3; do
  start=$(date +%s.%N)
  code=$(speak "{\"input\":\"$TEXT\",\"voice\":\"$VOICE\",\"response_format\":\"wav\"}" "$OUT/lat$i.wav")
  elapsed=$(echo "$(date +%s.%N) - $start" | bc)
  label=$([ $i = 1 ] && echo "cold " || echo "warm ")
  printf "  %s request %d: %.2fs (http %s, %s bytes)\n" "$label" "$i" "$elapsed" "$code" "$(stat -c%s "$OUT/lat$i.wav")"
done

echo "== all ${#VOICE_LIST[@]} voices"
for voice in "${VOICE_LIST[@]}"; do
  code=$(speak "{\"input\":\"Everything is ready, Master.\",\"voice\":\"$voice\",\"response_format\":\"wav\"}" "$OUT/$voice.wav")
  size=$(stat -c%s "$OUT/$voice.wav")
  [ "$code" = "200" ] && [ "$size" -gt 10000 ] && ok "voice=$voice ($size bytes)" || bad "voice=$voice (http $code, $size bytes)"
done

echo "== response formats"
for fmt in wav flac pcm mp3 opus aac; do
  code=$(speak "{\"input\":\"Testing.\",\"voice\":\"$VOICE\",\"response_format\":\"$fmt\"}" "$OUT/fmt.$fmt")
  if [ "$code" != "200" ]; then bad "$fmt (http $code)"; continue; fi
  if [ "$fmt" = "pcm" ]; then
    ok "$fmt ($(stat -c%s "$OUT/fmt.$fmt") bytes, headerless)"
  else
    rate=$(ffprobe -v error -show_entries stream=sample_rate -of default=nw=1:nk=1 "$OUT/fmt.$fmt" 2>/dev/null)
    # Opus is always 48 kHz; everything else keeps whatever the engine emits,
    # which IndexTTS reports as 22.05 kHz.
    want=$RATE; [ "$fmt" = "opus" ] && want=48000
    check "$fmt sample rate" "$rate" "$want"
  fi
done

echo "== failure paths"
check "unknown voice -> 400" \
  "$(speak '{"input":"x","voice":"nope"}' /dev/null)" "400"
if [ -n "$FOREIGN" ]; then
  check "bundle this server cannot serve -> 400" \
    "$(speak "{\"input\":\"x\",\"model\":\"$FOREIGN\"}" /dev/null)" "400"
fi
check "over-long input -> 400" \
  "$(speak "{\"input\":\"$(head -c $((MAX_INPUT_CHARS + 1)) /dev/zero | tr '\0' 'x')\"}" /dev/null)" "400"
check "empty input -> 400" "$(speak '{"input":"   "}' /dev/null)" "400"
check "bad format -> 400" \
  "$(speak '{"input":"x","response_format":"m4a"}' /dev/null)" "400"
check "no credentials -> 401" \
  "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/v1/audio/speech" "${JSON[@]}" -d '{"input":"x"}')" "401"
check "wrong credentials -> 401" \
  "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/v1/audio/speech" -H 'Authorization: Bearer wrong' "${JSON[@]}" -d '{"input":"x"}')" "401"

if [ -n "$SIBLING" ]; then
  echo "== retargeting (VRAM should not move across any of this)"
  model_header() { # body -> the bundle the server says it answered as
    curl -s -o /dev/null -D - -X POST "$BASE/v1/audio/speech" "${AUTH[@]}" "${JSON[@]}" -d "$1" \
      | grep -i '^x-vox-model:' | tr -d '\r' | cut -d' ' -f2
  }
  # A load answers with the worker it put the bundle on, which is not worker 0
  # when a pinned worker already holds the home bundle. Every check after a load
  # has to read that worker's health entry.
  load_worker() { # bundle [voice] -> the index that took the load
    local url="$BASE/v1/models/$1/load"
    if [ -n "${2:-}" ]; then url="$url?voice=$2"; fi
    curl -s "${AUTH[@]}" -X POST "$url" \
      | python3 -c 'import json,sys; print(json.load(sys.stdin).get("worker", 0))'
  }
  worker_model() { # index -> the bundle that worker is on
    curl -s "$BASE/health" | python3 -c '
import json, sys
workers = {w["index"]: w for w in json.load(sys.stdin)["workers"]}
print(workers[int(sys.argv[1])]["model"])
' "$1"
  }
  worker_retarget() { # index -> how long its last retarget took
    curl -s "$BASE/health" | python3 -c '
import json, sys
workers = {w["index"]: w for w in json.load(sys.stdin)["workers"]}
took = workers[int(sys.argv[1])].get("last_retarget_s")
print("        last_retarget_s: {}".format("unreported" if took is None else "%.2fs" % took))
' "$1"
  }
  # The bundle VOICE belongs to, which one server holding every character
  # need not have active.
  HOME_MODEL=$(model_header "{\"input\":\"Home.\",\"voice\":\"$VOICE\"}")
  check "sibling bundle answers as itself" \
    "$(model_header "{\"input\":\"Swapping.\",\"model\":\"$SIBLING\"}")" "$SIBLING"
  check "swapping back answers as the original" \
    "$(model_header "{\"input\":\"And back.\",\"model\":\"$HOME_MODEL\"}")" "$HOME_MODEL"

  # Prewarming is what a caller with advance notice uses instead of burning a
  # synthesis, so it has to actually move the server.
  W=$(load_worker "$SIBLING")
  check "prewarm moved the active bundle" "$(worker_model "$W")" "$SIBLING"
  worker_retarget "$W"
  # Naming the engine rather than a bundle, which is what a caller with one
  # station-wide model setting has to do to reach more than one character.
  ENGINE=$(curl -s "${AUTH[@]}" "$BASE/v1/models" | python3 -c '
import json, sys
home = sys.argv[1]
models = {m["id"]: m for m in json.load(sys.stdin)["data"]}
print(models.get(home, {}).get("backend", ""))
' "$HOME_MODEL")
  if [ -n "$ENGINE" ]; then
    check "engine name reaches the home bundle" \
      "$(model_header "{\"input\":\"Engine scope.\",\"model\":\"$ENGINE\",\"voice\":\"$VOICE\"}")" \
      "$HOME_MODEL"
    SIBLING_VOICE=$(curl -s "${AUTH[@]}" "$BASE/v1/models" | python3 -c '
import json, sys
models = {m["id"]: m for m in json.load(sys.stdin)["data"]}
print(models[sys.argv[1]]["default_voice"])
' "$SIBLING")
    check "engine name reaches the sibling by voice alone" \
      "$(model_header \
        "{\"input\":\"Other character.\",\"model\":\"$ENGINE\",\"voice\":\"$SIBLING_VOICE\"}")" \
      "$SIBLING"
    if [ -n "$FOREIGN" ]; then
      check "a voice from a bundle outside this scope is refused" \
        "$(speak "{\"input\":\"Nope.\",\"model\":\"$ENGINE\",\"voice\":\"$FOREIGN/x\"}" /dev/null)" \
        "400"
    fi
    check "prewarming an engine without a voice is refused" \
      "$(curl -s -o /dev/null -w '%{http_code}' -X POST "${AUTH[@]}" \
        "$BASE/v1/models/$ENGINE/load")" "400"
    W=$(load_worker "$ENGINE" "$SIBLING_VOICE")
    check "prewarming an engine by voice moved the active bundle" \
      "$(worker_model "$W")" "$SIBLING"
  fi

  # Everything after this assumes the bundle the run started on.
  W=$(load_worker "$HOME_MODEL")
  check "restored the original bundle" "$(worker_model "$W")" "$HOME_MODEL"
fi

echo "== concurrency (6 at once, queue depth 4)"
for i in $(seq 1 6); do
  speak '{"input":"Concurrent request.","voice":"'"$VOICE"'","response_format":"wav"}' "$OUT/c$i.wav" > "$OUT/c$i.code" &
done
wait
codes=$(cat "$OUT"/c*.code | sort | uniq -c | tr '\n' ' ')
echo "        statuses: $codes"
check "one rejected with 503" "$(grep -l 503 "$OUT"/c*.code 2>/dev/null | wc -l)" "1"

echo
echo "  $pass passed, $fail failed"
[ "$fail" -eq 0 ]
