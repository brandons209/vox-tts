"""Fixed sentence sets for evaluating a rendered voice.

Original text written for this project, addressed to a spoken-audio persona.

Three groups, because they fail differently:

- `id_*` and `expr_*` are short. The corpus is mean 2.5 s, so these are the
  utterance length the model has actually seen and should be its best case.
- `segue_*` are ordinary two-clause sentences, the everyday load.
- `long_*` run 20-30 s. Nothing in the training corpus exceeds 8.92 s, so these
  exist to expose whether prosody falls apart past the longest clip the model was
  ever shown. Do not drop them to save synthesis time; they are the point.

Keep the order stable: clip filenames are numbered from it, and the numbering is
what makes every engine's take on one line sort adjacently.
"""

from __future__ import annotations

from collections.abc import Sequence

EVAL_SENTENCES: list[tuple[str, str]] = [
    # -- short station identification ---------------------------------------
    ("id_station", "You're locked in to subwave, and I am so glad you're here."),
    ("id_back", "That was a good one. Stick around, because there is more coming."),
    ("id_time", "It is just past two in the morning, and we are still going strong."),
    # -- expressive one-liners ----------------------------------------------
    ("expr_excited", "Oh my gosh, did you hear that drop? I have to play it again!"),
    ("expr_wry", "Well. That did not go how I planned. Let us move on."),
    # -- ordinary segues -----------------------------------------------------
    ("segue_next", "Okay, okay, okay, you are going to love this next one. Trust me."),
    ("segue_request", "Somebody wrote in and asked for something a little slower, so here you go."),
    ("segue_weather", "It is absolutely pouring outside right now, so stay warm and stay tuned."),
    (
        "segue_shoutout",
        "A big hello to everyone listening from way out past the mountains tonight.",
    ),
    # -- long form, past anything in the training data ------------------------
    (
        "long_intro",
        "Good evening, and welcome back to the show. We have got a whole lot lined up "
        "for you tonight, including three brand new tracks that I have been sitting on "
        "all week, a couple of old favourites that I think deserve another spin, and "
        "somewhere in the middle of all that, I am going to attempt to explain why I "
        "have been humming the same eight notes since Tuesday. Let us get into it.",
    ),
    (
        "long_story",
        "So here is the thing about that last track. I found it completely by accident, "
        "at two in the morning, when I was supposed to be doing something else entirely. "
        "I clicked one wrong link, and forty minutes later I had listened to the whole "
        "record twice and forgotten what I was originally looking for. That happens more "
        "often than I would like to admit. But every so often it turns up something this "
        "good, so I am going to call it research and move on.",
    ),
    (
        "long_outro",
        "That is just about all the time we have together tonight, which always seems to "
        "arrive faster than it should. Thank you for keeping me company, whether you have "
        "been here since the very beginning or you tuned in about four minutes ago. Get "
        "some rest if you can, be kind to somebody tomorrow, and I will be right back "
        "here at the same time doing all of this over again. Take care of yourselves.",
    ),
]

# A second set, same shape, for gating anything trained on this corpus.
#
# The twelve above have been listened to often enough to be over-familiar,
# which makes fine distinctions hard to call. These are unheard, so a preference
# on them is a preference about the model rather than about a clip somebody
# already knows. Same group balance, so the two sets stay comparable.
EVAL_SENTENCES_V2: list[tuple[str, str]] = [
    # -- short station identification ---------------------------------------
    ("id_hello", "Hey, hey, you found us. This is subwave, and I am not going anywhere."),
    ("id_dial", "You are riding the subwave signal all night, straight through until morning."),
    ("id_late", "Somewhere out there it is already tomorrow. In here, it is still tonight."),
    # -- expressive one-liners ----------------------------------------------
    ("expr_delight", "Okay, that bassline just did something to my brain. Give me a second."),
    ("expr_flat", "Right. So apparently the coffee machine has opinions now. Anyway."),
    # -- ordinary segues -----------------------------------------------------
    ("segue_pickup", "Speaking of which, this next one has been stuck in my head for six days."),
    ("segue_dedicate", "This one is for whoever is still awake and pretending that they are not."),
    ("segue_quiet", "Let us bring it down for a couple of songs, and then we climb right back up."),
    ("segue_thanks", "Thank you for every message tonight. I read all of them, and I mean that."),
    # -- long form, past anything in the training data ------------------------
    (
        "long_welcome",
        "Well, good evening, and look at that, you are here again. I have spent most of "
        "today rearranging the running order about nine separate times, which means what "
        "you are about to hear is either the best set I have ever put together or a "
        "complete disaster, and honestly I will not know which until we get to the end "
        "of it. Either way, you are stuck with me now, so let us find out together.",
    ),
    (
        "long_ramble",
        "Here is something I have been thinking about all week. There is a particular "
        "kind of song that only makes sense after midnight. You can play it in the "
        "afternoon and it just sits there, doing nothing, and then the sun goes down and "
        "suddenly it is the most important piece of music ever recorded. I have no "
        "explanation for this. I have stopped looking for one. I just build the show "
        "around it and hope you are awake at the right moment.",
    ),
    (
        "long_signoff",
        "And that is where we have to leave it for tonight, which feels early, because "
        "it always feels early. If tonight was a rough one, I hope a couple of these "
        "helped a little. If it was a good one, then I hope I did not get in the way too "
        "much. Drink some water, put your phone down eventually, and come back and find "
        "me at the same time tomorrow. I will have the lights on. Goodnight.",
    ),
]

# A third set, for gating a model trained on joined long-form rows.
#
# The balance deviates from V1 and V2 on purpose: four long lines instead of
# three, at the cost of one segue. Long-form endings are the defect this set
# exists to judge, and each long line here closes on a real cadence (a sign-off
# that resolves) rather than trailing off mid-thought, because
# "the ending falls flat" is unjudgeable on a line that has no ending.
EVAL_SENTENCES_V3: list[tuple[str, str]] = [
    # -- short station identification ---------------------------------------
    ("id_night", "It is the middle of the night and you are exactly where you should be."),
    ("id_signal", "Still here, still loud, still subwave. Nothing has changed in the last hour."),
    ("id_company", "If you are up, I am up. That is the arrangement and I intend to keep it."),
    # -- expressive one-liners ----------------------------------------------
    ("expr_thrilled", "No, wait, listen to what the drums do here. There. Did you catch that?"),
    ("expr_dry", "I had a whole introduction written for this one. I have lost the paper."),
    # -- ordinary segues -----------------------------------------------------
    ("segue_switch", "Enough of that mood entirely. We are going somewhere brighter for a while."),
    (
        "segue_promise",
        "Hold on to this one, because the track after it is the reason I built tonight.",
    ),
    (
        "segue_letter",
        "Someone sent in the kindest message about a song, so obviously I am playing it.",
    ),
    # -- long form, past anything in the training data ------------------------
    (
        "long_opener",
        "Right, we are on, the lights are down, and I have got about four hours of "
        "music and one very long story to get through before the sun comes up. I "
        "will warn you now that the story does not really have a point, and that I "
        "am going to tell it anyway, in pieces, between songs, until either you or "
        "I lose track of where it was going. Let us start with something gentle.",
    ),
    (
        "long_tangent",
        "There is a thing that happens when you have been awake too long, where "
        "ordinary music starts sounding enormous. I do not think the songs change. "
        "I think we do. Everything gets a little closer and a little slower and the "
        "small parts you never noticed suddenly seem deliberate. I have chased that "
        "feeling for years and I still cannot summon it on purpose. All I can do is "
        "put the right record on and wait.",
    ),
    (
        "long_thanks",
        "Before we go any further I want to say something properly, because I keep "
        "meaning to and then playing another song instead. Thank you for choosing "
        "to spend the middle of your night here. There are a great many places you "
        "could be and a great many things you could be listening to, and you picked "
        "this one. I do not take that lightly. Right. That is the sincere part done.",
    ),
    (
        "long_goodnight",
        "And that is us, done for another night, more or less on time for once. I "
        "hope something in the last few hours landed the way you needed it to. If "
        "it did not, come back tomorrow and we will try again with different songs. "
        "Turn something off, drink a glass of water, and let yourself stop for a "
        "while. I will be right here when you get back. Goodnight, and take care.",
    ),
]

# A fourth set, in a quieter register, for voices that do not shout.
#
# V1 to V3 are all written for one persona: fast, bouncy, performative. A
# soft-spoken voice would never say "you are stuck with me now". Judging such a
# voice on lines that push against its temperament makes the call harder for no
# reason, so this set says what it would say.
#
# Almost all long form, because short lines do not separate the arms at all.
# Every long line still closes on a cadence that resolves, for the reason V3
# gives.
EVAL_SENTENCES_V4: list[tuple[str, str]] = [
    # -- short, kept only so the set can stand alone ---------------------------
    ("id_soft", "Hello. This is subwave, and I am very glad you decided to stay up with us."),
    ("expr_soft", "Oh, that is lovely. I think that might be my favourite part of the song."),
    # -- long form, mellow ----------------------------------------------------
    (
        "long_soft_welcome",
        "Hello, and welcome back. I hope today was gentle with you. I have put "
        "together some quieter things for tonight, because it felt like the sort of "
        "evening that wanted quieter things. There is nothing here that will startle "
        "you, I promise. And if you would rather leave this on in the background and "
        "not really listen at all, that is perfectly fine. I will be here either way.",
    ),
    (
        "long_soft_story",
        "I wanted to tell you about this next one, if that is all right. I found it a "
        "very long time ago, on an afternoon when I was not looking for anything at "
        "all, and I have kept coming back to it ever since. I do not think it is a "
        "famous song. I am not sure anyone else I know has heard it. But it has been "
        "very kind to me over the years, and I thought that you might like it too.",
    ),
    (
        "long_soft_goodnight",
        "That is all we have for tonight, and I hope it was what you needed. Thank you "
        "for keeping me company. It means more than I know how to say properly. Please "
        "try to get some sleep, and be gentle with yourself tomorrow, even if tomorrow "
        "turns out to be a difficult one. I will be right here at the same time, with "
        "more quiet songs, if you would like to come back. Goodnight. Sleep well.",
    ),
]

# A fifth set, ornate rather than quiet, for voices that perform.
#
# V4 solved half the problem V1 to V3 create, but its answer is a mellow
# register, and a theatrical voice is not mellow: it is fastidious and pleased
# with itself. Judging such a voice on lines that ask it to be soothing is the
# same rigged test as judging a soft voice on lines that ask it to shout.
#
# Long form for the reason V4 gives, and every long line still closes on a
# cadence that resolves.
EVAL_SENTENCES_V5: list[tuple[str, str]] = [
    # -- short, kept only so the set can stand alone ---------------------------
    ("id_grand", "Good evening, darlings. You have found subwave, and your timing is exquisite."),
    ("expr_grand", "Oh, that is simply divine. I could listen to that passage all evening."),
    # -- long form, ornate ----------------------------------------------------
    (
        "long_grand_welcome",
        "Good evening, and welcome back to subwave. I have spent rather longer than I "
        "care to admit arranging tonight's selection, and I refuse to apologise for it, "
        "because the order matters enormously. One does not simply throw songs at "
        "people. There is a shape to an evening, and I fully intend to give you a "
        "beautiful one. So do settle in. You are in very good hands.",
    ),
    (
        "long_grand_tangent",
        "Now, before we go on, I simply must say something about this next piece. It is "
        "not fashionable. It has not been fashionable for a very long time, and I "
        "suspect it never truly was. But there is a moment, roughly halfway through, "
        "where the whole arrangement opens up like a well cut seam, and every single "
        "time I hear it I forgive the rest entirely. Do listen for it.",
    ),
    (
        "long_grand_goodnight",
        "And that, I am afraid, is where we must leave things tonight. Thank you for "
        "spending your evening with me. It has been an absolute pleasure, as it always "
        "is. Do try to get some rest, and if you insist on staying up, at least stay up "
        "doing something worth the hours. I shall be right here tomorrow with something "
        "new, and something rather good. Goodnight, darlings.",
    ),
]

# A sixth set, for the things that are not words.
#
# The other five are written in clean prose, but the text a spoken persona is
# actually handed comes from a chat model, and chat models write laughter,
# stage directions, stretched vowels and false starts. IndexTTS has no syntax
# for any of it and reads whatever spelling it gets. Short lines are kept on
# purpose: the sound is the thing under test, not long-form prosody.
EVAL_SENTENCES_NW: list[tuple[str, str]] = [
    ("nw_laugh", "Hahaha! Okay, okay, I did not see that coming at all."),
    ("nw_giggle_mid", "And then the whole stage just, hehehe, sorry, the whole stage collapsed."),
    # Stage directions, the way a chat model writes them.
    ("nw_asterisk", "*giggles* You caught me. I was dancing in the booth again."),
    ("nw_ugh", "Ugh. The power went out right in the middle of the best part."),
    ("nw_gasp", "Ahh! You will never guess who just called the request line!"),
    ("nw_stretch", "That was sooooo good. Like, sooooo good. Yaaaay!"),
    ("nw_onomatopoeia", "The bass hits like kaboom, and then whoosh, it is gone."),
    ("nw_madeup", "A fantabulous hello to everypony in Ponyville, Manehattan and Canterlot!"),
    ("nw_stutter", "I-I didn't mean, wait, no, what I mean is, it's not that I don't like it."),
    # Upstream index-tts#380: the front end expands contractions.
    (
        "nw_contractions",
        "That's the one we've been waiting for, it's finally here, and you'd better not "
        "touch that dial.",
    ),
    (
        "nw_long_laugh",
        "Okay, so, hahaha, I have to tell you what just happened. I reached for the next "
        "record, and the whole stack went sliding off the desk, and now there are records "
        "everywhere, and I mean everywhere. Ugh. It's fine. It's totally fine. We are "
        "going to play whatever landed on top, and it is going to be sooooo good.",
    ),
    (
        "nw_long_sigh",
        "Hmmmm. You know what, I think we need something slower. Haaah. It has been a "
        "long night, and I-I think everyone listening has earned a little quiet. So "
        "here's one that always makes me feel like the room got a bit warmer. Mmm. Yeah. "
        "This one.",
    ),
]

SENTENCE_SETS: dict[str, list[tuple[str, str]]] = {
    "v1": EVAL_SENTENCES,
    "v2": EVAL_SENTENCES_V2,
    "v3": EVAL_SENTENCES_V3,
    "v4": EVAL_SENTENCES_V4,
    "v5": EVAL_SENTENCES_V5,
    "nw": EVAL_SENTENCES_NW,
}

# Sentence key -> 1-based position, for filenames that sort in authored order.
# Each set numbers from 1 independently; the keys are distinct, so clips from
# different sets never collide even in one directory.
INDEX: dict[str, int] = {}
for _sentences in SENTENCE_SETS.values():
    INDEX.update({key: i for i, (key, _) in enumerate(_sentences, 1)})


def merged(names: Sequence[str]) -> list[tuple[str, str]]:
    """One list from several set names, in the order given.

    Gating a directory that holds clips from two sets needs both sets' texts at
    once: `gate` scores an unknown key at zero letters and skips its ASR without
    saying so, so a half-known set half-gates in silence.
    """
    out: list[tuple[str, str]] = []
    for name in names:
        out.extend(SENTENCE_SETS[name])
    return out


def output_name(engine: str, key: str) -> str:
    """Clip filename: sentence number first so every engine's take on one line
    sorts adjacently, which is how the A/B listening is actually done.
    """
    return f"{INDEX[key]:02d}_{key}__{engine}.wav"


# Alternative spellings of some `nw` lines, rendered under the same key and a
# different tag so each sits beside its plain take. Keys without an entry are
# skipped rather than rendered twice.
#
# `respelled` is for engines without tags: what to type to get the sound.
VARIANTS: dict[str, dict[str, str]] = {
    "respelled": {
        "nw_laugh": "Ha ha ha! Okay, okay, I did not see that coming at all.",
        "nw_giggle_mid": "And then the whole stage just, heh heh heh, sorry, the whole stage "
        "collapsed.",
        "nw_asterisk": "Hee hee! You caught me. I was dancing in the booth again.",
        "nw_gasp": "Ah! You will never guess who just called the request line!",
        "nw_stretch": "That was so, so good. Like, so, so good. Yay!",
        "nw_madeup": "A fan-tabulous hello to every pony in Ponyville, Mane-hattan and Canterlot!",
        "nw_contractions": "Thats the one weve been waiting for, its finally here, and youd "
        "better not touch that dial.",
    },
}


def with_variant(sentences: Sequence[tuple[str, str]], name: str) -> list[tuple[str, str]]:
    """The lines a variant rewrites, with its text, in the set's order."""
    texts = VARIANTS[name]
    return [(key, texts[key]) for key, _ in sentences if key in texts]
