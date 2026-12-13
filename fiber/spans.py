"""Pair the ten-command camera clock with planning horizons that land on updates."""

from __future__ import annotations

from .interval import TRIALS as ORIGINAL
from .interval import Interval, Ten


def window(commands):
    """Decrease a capped horizon in tens. A half interval ends with five zeros."""
    if type(commands) is not int or commands < 10 or commands % 5:
        raise ValueError("Use a whole number of five-command blocks")
    return tuple(min(5, t // 5) for t in range(commands, 0, -10))


SPLITS = {
    "thirds": (30, 30, 30),
    "forty": (40, 50),
    "fifty": (50, 40),
    "early": (30, 60),
    "late": (60, 30),
    "descending": (40, 30, 20),
    "turn": (30, 40, 20),
    "first25": (25, 30, 30),
    "middle25": (30, 25, 30),
    "last25": (30, 30, 25),
    "long25": (25, 60),
    "pair25": (25, 25, 30),
    "first35": (35, 50),
    "middle35": (30, 35, 20),
}
OPTIONS = {
    k: Interval(tuple(n for duration in spans for n in window(duration)))
    for k, spans in SPLITS.items()
}
OPTIONS.update(rolling=ORIGINAL["rolling"], gentle=Interval((5, 3, 2) * 3))


def build(file, device, choice):
    return Ten(file, device, OPTIONS[choice])
