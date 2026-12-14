"""Length-matched augmentation specified after inspecting the development errors."""

from __future__ import annotations

import re

import numpy as np

from .modifier_phrases import PACE, SKIP, phrases

# Within a pair change the request for smoothness while matching word count.
# Neither "and" nor politeness should determine the correct field.
ADVERBS = (
    ("now", "smoothly"),
    ("please", "steadily"),
    ("here", "gently"),
    ("for me", "without jerks"),
    ("right now", "without shaking"),
    ("this time", "more smoothly"),
    ("as requested", "more steadily"),
    ("this once", "without jolts"),
    ("if possible", "very smoothly"),
    ("on this run", "with less shaking"),
    ("for this move", "with less jerk"),
    ("on this trip", "without sudden changes"),
    ("for this one", "without any jerks"),
)
CLAUSES = (
    ("keep going", "stay smooth"),
    ("go ahead", "be steady"),
    ("move along", "avoid shaking"),
    ("do that now", "keep it smooth"),
    ("make the move", "keep it steady"),
    ("continue this move", "avoid sudden jolts"),
    ("follow the path", "make it smoother"),
    ("stay on course", "avoid any jerks"),
    ("continue along here", "make it steadier"),
    ("finish the motion", "make it smooth"),
)
SHORT = (
    (
        "slower",
        "slow",
        "more slowly",
        "at low speed",
        "a bit slower",
        "less speed",
        "at a slower pace",
        "slowly",
        "slow it",
        "a little slower",
        "take it easy",
        "a slower speed",
    ),
    (
        "same speed",
        "same pace",
        "as before",
        "as usual",
        "at normal speed",
        "as fast as before",
        "normal speed",
        "at this pace",
        "at regular speed",
        "no faster",
        "at the same speed",
        "at medium speed",
    ),
    (
        "faster",
        "fast",
        "more quickly",
        "at high speed",
        "a bit faster",
        "more speed",
        "at a faster pace",
        "quickly",
        "in a hurry",
        "a little faster",
        "hurry",
        "a faster speed",
    ),
)
STARTS = (
    "",
    "please ",
    "can you ",
    "could you ",
    "now ",
    "just ",
    "try to ",
    "we need you to ",
    "for this move ",
    "would you ",
    "i would like you to ",
    "i need you to ",
)
ENDS = ("", " this time", " on this run", " please", " right now", " for me")
OTHER = (
    "stand still",
    "hold on",
    "halt",
    "stop",
    "pause the move",
    "wait here",
    "cancel",
    "go back",
    "take another route",
    "reverse direction",
    "switch the goal",
    "choose another destination",
    "go two ways",
    "change direction",
    "tell me a story",
    "wait a moment",
    "start over",
    "pause here",
)


def normalize(s):
    return " ".join(re.findall("[a-z]+", s.lower()))


def extras(count=240):
    if not 0 < count <= 500:
        raise ValueError("Expected 1 to 500 additional requests per class")
    rng = np.random.default_rng(307109)

    def pick(rows):
        return rows[int(rng.integers(len(rows)))]

    prior = phrases()
    used = {normalize(t) for part in prior.values() for t, _ in part}
    result = []
    for pace in range(3):
        total = 0
        for _ in range(10000):
            if total == count:
                break
            mode = total % 5
            if mode in (0, 1):
                mid = pick(PACE[pace])
                phrases2 = [mid + " " + adverb for adverb in pick(ADVERBS)]
            elif mode == 2:
                cmd = pick(PACE[pace])
                pair = pick(CLAUSES)
                joint = pick((" and ", " but ", ", "))
                reverse = rng.random() < 0.5
                phrases2 = [joint.join((cmd, p) if reverse else (p, cmd)) for p in pair]
            else:
                word = pick(SHORT[pace])
                neutral, change = pick(
                    (
                        ("keep going", "stay smooth"),
                        ("that's it", "be steady"),
                        ("this time", "no shaking"),
                        ("keep moving", "no jerks"),
                        ("for me", "no jolts"),
                        ("on this one", "keep it smooth"),
                        ("as you go", "without any jerks"),
                        ("like that", "more smoothly"),
                        ("right now", "more steadily"),
                    )
                )
                phrases2 = [
                    (word + ", " + p if mode == 3 else p + ", " + word) for p in (neutral, change)
                ]
            before = (
                pick(("", "", "please ", "could you ", "now "))
                if mode < 3
                else pick(("", "", "please, ", "for this part, "))
            )
            pair = [before + s for s in phrases2]
            if any(normalize(t) in used or len(t) > 92 for t in pair):
                continue
            if len(pair[0].split()) != len(pair[1].split()):
                raise ValueError("Unmatched lengths")
            for i, t in enumerate(pair):
                used.add(normalize(t))
                result.append((t, 2 * pace + i))
            total += 1
        if total != count:
            raise ValueError("Insufficient distinct directives")
    for _ in range(20000):
        if len(result) == 7 * count:
            break
        t = pick(STARTS) + pick(OTHER + SKIP) + pick(ENDS)
        if normalize(t) not in used:
            used.add(normalize(t))
            result.append((t, 6))
    if len(result) != 7 * count:
        raise ValueError("Insufficient declines")
    return tuple(result)
