"""Additional English phrasing and eSpeak voices for the normalization comparison."""

from .modifier_balance import extras, normalize
from .modifier_phrases import RENDERINGS, phrases

VOICES = (("en-gb-x-gbclan+f1", 157), ("en-us+m2", 182), ("en-gb-x-gbcwmd", 167), ("en-us+f5", 173))
FRESH = (
    (
        "would you slow down a bit",
        "we have time so take it slowly",
        "i would prefer a slower speed",
        "move at half the pace",
        "let's do this more slowly",
        "there's no hurry here",
        "could you lower your speed",
        "you are going much too fast",
        "turn the speed down a little",
        "take your time getting across",
        "go a bit slower than that",
        "we can afford to slow down",
    ),
    (
        "ease off the speed and smooth out the motion",
        "slow down and try not to shake",
        "slower please and make it fluid",
        "be steady as you reduce your speed",
        "take it easy and go smoothly",
        "move slowly with no sudden changes",
        "keep a gentle and slow pace",
        "go at low speed with less jerk",
        "i need slow smooth motion",
        "slow down and make this less jerky",
        "go easy and keep your hand steady",
        "without shaking, move a little slower",
    ),
    (
        "stick to your present speed",
        "that speed is good, keep it",
        "leave the timing as it is",
        "move at a medium pace",
        "you can go at your usual speed",
        "keep doing that at the same rate",
        "continue with the normal speed",
        "there is no need to go faster or slower",
        "don't speed up or slow down",
        "same rate as the last time",
        "hold the speed where it is",
        "i want the pace to stay constant",
    ),
    (
        "keep the pace and lose the shake",
        "make it smoother with no change in speed",
        "same pace as before but more steady",
        "a little steadier at normal speed",
        "stay smooth and use your usual speed",
        "please don't slow down, just steady it",
        "avoid any jolts at this speed",
        "at the same pace remove the jerks",
        "regular speed with smooth movement",
        "less shaking but no change of pace",
        "can you smooth that out at the current speed",
        "steady the motion and keep that speed",
    ),
    (
        "please go a little quicker",
        "we're late, get there fast",
        "go faster than before",
        "cut the time it takes",
        "take it up a notch",
        "move at a higher speed",
        "could you hurry a little",
        "i am in a rush",
        "get to the goal faster",
        "please increase your pace",
        "speed this move up",
        "cover the distance more quickly",
    ),
    (
        "move a little quicker without shaking",
        "go faster and make this smooth",
        "i need more speed with less shaking",
        "do this in a hurry but stay smooth",
        "smooth the movement and pick up speed",
        "increase your speed and avoid sudden changes",
        "we need a quick steady move",
        "go at top speed but keep it smooth",
        "speed things up without the jerks",
        "go more quickly and make it fluid",
        "faster with a steady motion please",
        "make it quick without any jolts",
    ),
    (
        "wait until i tell you to move",
        "let's cancel that",
        "hold your position",
        "do not continue",
        "don't take another step",
        "stand by for my next instruction",
        "choose a new destination",
        "turn around and come back",
        "slow down and speed up at once",
        "tell me what you see",
        "what day is it today",
        "move to a different place",
    ),
)


def requests():
    seen = {normalize(t) for group in [*phrases().values(), extras()] for t, _ in group}
    reserved = [(t, k) for k, choices in enumerate(FRESH) for t in choices]
    if len(FRESH) != 7 or not all(len(z) == 12 for z in FRESH) or len(VOICES) != 4:
        raise ValueError("Missing evaluation rows")
    if {v for v, _ in VOICES} & {v for part in RENDERINGS.values() for v, _ in part}:
        raise ValueError("Repeated voice")
    for t, _ in reserved:
        if normalize(t) in seen or len(t.encode()) > 96:
            raise ValueError("Repeated or long phrasing " + t)
        seen.add(normalize(t))
    return tuple(reserved)
