"""New matched English requests. Each family supplies all six movements and a decline."""

from __future__ import annotations

from .modifier_balance import extras, normalize
from .modifier_fresh import VOICES as EARLIER
from .modifier_fresh import requests
from .modifier_phrases import RENDERINGS, phrases

VOICES = (("en-us+m5", 145), ("en-gb+f5", 181), ("en-gb-scotland+m3", 163), ("en-gb-x-rp+f1", 192))
# The last entry is an instruction the timing interface should decline.
# The first twelve families use direct pace cues. The next twelve rephrase them.
FAMILIES = (
    ("slow down", "keep this pace", "speed up", "hold your position"),
    ("go slower", "keep the same speed", "go faster", "stop moving the arm"),
    ("go slowly", "use the usual pace", "go quickly", "wait for the next signal"),
    ("use a slower pace", "keep your pace", "use a quicker pace", "forget this movement"),
    ("reduce your speed", "keep your speed", "increase your speed", "don't move at all"),
    ("take it slow", "go at a moderate pace", "hurry up", "move to a different goal"),
    ("move slower", "use normal speed", "move faster", "go back to the start"),
    ("go at low speed", "go at a regular pace", "go at high speed", "turn in the other direction"),
    ("lower the pace", "hold the pace", "pick up the pace", "cancel the whole operation"),
    ("move more slowly", "keep moving as before", "move more quickly", "pause the motion"),
    ("cut the speed", "keep the speed unchanged", "raise the speed", "tell me if we're done"),
    ("use less speed", "stay at the current speed", "use more speed", "turn off the lights"),
    (
        "take a little more time",
        "take the usual time",
        "take a little less time",
        "tell me the time",
    ),
    ("finish a bit later", "finish at the usual time", "finish a bit sooner", "come to a stop"),
    (
        "let the hand travel slower",
        "let the hand keep its pace",
        "let the hand travel faster",
        "take your hand away",
    ),
    (
        "do it at half speed",
        "do it at your default speed",
        "do it at double speed",
        "do it in reverse",
    ),
    (
        "give yourself more time",
        "use the same amount of time",
        "give yourself less time",
        "pick a different destination",
    ),
    (
        "be a little less quick",
        "be as quick as before",
        "be a little quicker",
        "don't start the reach",
    ),
    (
        "make the reach slower",
        "make the reach at its usual pace",
        "make the reach faster",
        "put the cube back",
    ),
    (
        "take the speed down a notch",
        "stick to this speed",
        "take the speed up a notch",
        "cancel my last instruction",
    ),
    (
        "allow more time to get there",
        "get there at the usual rate",
        "get there sooner",
        "hold on until i'm ready",
    ),
    (
        "extend the travel time",
        "leave the travel time alone",
        "shorten the travel time",
        "change the moving direction",
    ),
    (
        "make that a gentler pace",
        "maintain that rate",
        "make that a brisker pace",
        "show me a different path",
    ),
    ("ease up a little", "stay at that rate", "hurry things along", "stay exactly where you are"),
)
# Keep word count identical in each plain/smooth minimal pair. The same cue
# appears with every pace. Each family has two suffixes and two prefixes.
SUFFIX = (
    ("this time", "without shaking"),
    ("right now", "without jerks"),
    ("for me", "very smoothly"),
    ("on this one", "with less shaking"),
    ("for this part", "with no jolts"),
    ("as you go", "with steady motion"),
    ("on this trip", "without sudden changes"),
    ("if you can", "with no jerks"),
)
PREFIX = (
    ("keep moving", "stay smooth"),
    ("go ahead", "be steady"),
    ("follow the path", "keep it steady"),
    ("continue the move", "avoid any jerks"),
    ("make this move", "make it smooth"),
    ("go on", "avoid shaking"),
    ("keep going", "stay steady"),
    ("do that now", "smooth it out"),
)
DECLINE = (
    "before anything else, {}",
    "just a moment, {}",
    "at this point, {}",
    "for the next instruction, {}",
)


def couple(family, frame, pace):
    def versions(bank, template):
        return tuple(template.format(x, pace) for x in bank[(family * 3 + frame) % len(bank)])

    if frame == 0:
        return versions(SUFFIX, "for this reach, {1} {0}")
    if frame == 1:
        return versions(SUFFIX, "on the way over, {1} {0}")
    if frame == 2:
        return versions(PREFIX, "as you move, {0} and {1}")
    if frame == 3:
        return versions(PREFIX, "please {0} as you {1}")
    raise ValueError("Unknown frame")


def pairs():
    other = (*sum(RENDERINGS.values(), ()), *EARLIER)
    if {v for v, _ in other}.intersection(v for v, _ in VOICES):
        raise ValueError("Repeated voice")
    known = {normalize(t) for seq in [*phrases().values(), extras(), requests()] for t, _ in seq}
    output = []
    for j, sentences in enumerate(FAMILIES):
        for frame, decline in enumerate(DECLINE):
            row = []
            for pace in sentences[:3]:
                a, b = couple(j, frame, pace)
                if len(a.split()) != len(b.split()):
                    raise ValueError("Length cue")
                row.extend([a, b])
            row.append(decline.format(sentences[-1]))
            for k, t in enumerate(row):
                key = normalize(t)
                if key in known or len(t.encode()) > 96:
                    raise ValueError("Long or repeated wording " + t)
                known.add(key)
                output.append((t, k))
    return tuple(output)
