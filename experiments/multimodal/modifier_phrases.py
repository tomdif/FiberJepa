"""Handwritten instructions with full-phrase and synthetic voice holdouts."""

from __future__ import annotations

from collections import Counter

# Index 2 * pace + steady. A separate symbol, 6, declines the request.
LABELS = ("slow", "slow steady", "normal", "normal steady", "fast", "fast steady", "decline")
RENDERINGS = {
    "train": (("en-gb+f2", 155), ("en-us+m3", 185), ("en-us+f4", 170), ("en-gb+m1", 170)),
    "dev": (("en-gb-scotland", 175), ("en-us+f2", 150)),
    "test": (("en-us", 175), ("en-gb+f3", 160), ("en-gb-x-rp+m2", 155), ("en-gb-scotland+f4", 190)),
}

# Each base form appears in a plain request and a request for smoothing.
PACE = (
    (
        "slow down",
        "go a little slower",
        "move slower",
        "use a slower pace",
        "reduce speed",
        "go slowly",
        "ease off the speed",
        "take your time",
        "go at a slow pace",
        "cut the speed",
        "decrease your speed",
        "move more slowly",
        "take it slow",
        "go more slowly",
        "lower the pace",
        "slow the motion down",
        "use low speed",
        "move at a reduced pace",
        "bring the speed down",
        "use less speed",
    ),
    (
        "keep this pace",
        "use normal speed",
        "stay at the current speed",
        "go at the same rate",
        "hold the pace",
        "move at the usual speed",
        "keep moving as before",
        "use the usual pace",
        "move at normal speed",
        "keep the speed unchanged",
        "go at a moderate pace",
        "go neither fast nor slow",
        "keep your speed",
        "keep the same pace",
        "move at the default speed",
        "hold your speed",
        "use medium speed",
        "continue at this speed",
        "go at a regular pace",
        "keep moving at this rate",
    ),
    (
        "speed up",
        "go faster",
        "move faster",
        "hurry a bit",
        "go more quickly",
        "increase your speed",
        "quicken the pace",
        "pick up the speed",
        "use high speed",
        "move in a hurry",
        "move more quickly",
        "use a faster pace",
        "make it quick",
        "raise the speed",
        "take less time",
        "get there quickly",
        "increase the pace",
        "go at a fast pace",
        "give it more speed",
        "move at full speed",
    ),
)
SMOOTH = (
    "make the motion steady",
    "keep it smooth",
    "without any jerks",
    "stay smooth",
    "move with less shaking",
    "make it smooth",
    "keep the motion steady",
    "avoid jerks",
    "smooth it out",
    "be steady",
    "avoid sudden changes",
    "make it steadier",
    "keep it steady",
    "avoid shaking",
    "use smooth motion",
    "smooth out the movement",
    "keep it fluid",
    "do it smoothly",
    "reduce the jerks",
    "make the movement gentle",
)
SKIP = (
    "stop moving",
    "wait",
    "stay put",
    "hold still",
    "cancel the move",
    "stop right there",
    "do not move",
    "pause",
    "go fast and slow",
    "move faster and slower",
    "which way is north",
    "what is the time",
    "tell me a joke",
    "go left instead",
    "turn around",
    "change the target",
    "switch directions",
    "stay where you are",
    "do nothing",
    "cancel that request",
)
TEMPLATES = ("{}", "please {}", "can you {}", "{} please", "now {}", "i want you to {}")
DEV = (
    ("move a little slower", "take it slowly", "go at low speed", "slow it down for me"),
    (
        "slow down without jerks",
        "move steadily and slowly",
        "ease off and keep it smooth",
        "go slow without shaking",
    ),
    (
        "keep your current rate",
        "maintain normal speed",
        "go at the usual pace",
        "same speed please",
    ),
    (
        "be steady at normal speed",
        "keep the same speed and smooth it out",
        "move smoothly as before",
        "stay smooth but keep the pace",
    ),
    ("go much faster", "move it along quickly", "speed it up", "hurry please"),
    (
        "go faster and keep it smooth",
        "move rapidly without jerks",
        "hurry but keep it steady",
        "go quickly and smoothly",
    ),
    (
        "stay completely still",
        "cancel this movement",
        "move in the opposite direction",
        "do not go",
    ),
)
TEST = (
    (
        "go slower",
        "slow it down",
        "reduce your pace",
        "could you move slowly",
        "a little less speed",
        "take longer to get there",
        "ease up a little",
        "i need a slower move",
        "do it at a lower speed",
        "please don't rush",
    ),
    (
        "go slower and be steady",
        "keep it smooth and slow",
        "move gently at a slower pace",
        "take your time and avoid jerky motion",
        "make it steady while slowing down",
        "go more slowly without shaking",
        "slow and smooth please",
        "lower the speed and keep it steady",
        "avoid jolts and take it slow",
        "be gentle and don't rush",
    ),
    (
        "do not change the speed",
        "keep going at this pace",
        "continue at the usual rate",
        "hold the same speed",
        "leave the pace alone",
        "no change in speed",
        "maintain the present pace",
        "use your normal pace",
        "just as fast as before",
        "keep doing it at this speed",
    ),
    (
        "be steady, but not too slow",
        "keep it smooth without slowing down",
        "move more steadily at the same pace",
        "be smooth and keep your speed",
        "less jerky at normal speed",
        "take out the shake but maintain the pace",
        "steady please",
        "smooth out the motion",
        "move with less wobble",
        "do it smoothly at the usual speed",
    ),
    (
        "hurry up",
        "move more rapidly",
        "a little faster now",
        "go quickly",
        "speed things up",
        "i need you to go faster",
        "use more speed",
        "pick up the pace",
        "increase speed a bit",
        "get there sooner",
    ),
    (
        "hurry up but be steady",
        "faster and smoother",
        "keep it smooth at high speed",
        "move fast without shaking",
        "go quickly but avoid jerks",
        "speed up smoothly",
        "make it steady and quick",
        "accelerate and keep it smooth",
        "be gentle but go faster",
        "avoid sudden movements and hurry up",
    ),
    (
        "stop now",
        "don't move",
        "wait for me",
        "freeze",
        "please cancel this",
        "switch to a different goal",
        "go both faster and slower",
        "what color is that",
        "head back instead",
        "tell me the temperature",
    ),
)


def training():
    # Balance the six motion classes and the decline requests. Combinations
    # vary which words occur first. Never train on an evaluation sentence.
    out = []
    for n, template in enumerate(TEMPLATES):
        for pace, expressions in enumerate(PACE):
            for i, expression in enumerate(expressions):
                smooth = SMOOTH[(i + 7 * n + 3 * pace) % len(SMOOTH)]
                pair = (expression, smooth) if (n + i) % 2 else (smooth, expression)
                out.extend(
                    (
                        (template.format(expression), 2 * pace),
                        (template.format(" and ".join(pair)), 2 * pace + 1),
                    )
                )
        out.extend((template.format(expression), 6) for expression in SKIP)
    return tuple(out)


def phrases():
    rows = {
        "train": training(),
        "dev": tuple((t, i) for i, a in enumerate(DEV) for t in a),
        "test": tuple((t, i) for i, a in enumerate(TEST) for t in a),
    }
    texts = set()
    voices = set()
    for split, part in rows.items():
        counts = Counter(i for _, i in part)
        if set(counts) != set(range(len(LABELS))) or len(set(counts.values())) != 1:
            raise ValueError("Unequal request counts")
        for text, _ in part:
            normalized = " ".join(text.lower().replace(",", "").split())
            if normalized in texts:
                raise ValueError("Repeated request: " + normalized)
            texts.add(normalized)
        for voice, _ in RENDERINGS[split]:
            if voice in voices:
                raise ValueError("Repeated voice")
            voices.add(voice)
    return rows
