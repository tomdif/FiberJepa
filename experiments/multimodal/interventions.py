"""Developer comparisons on door relocation, contact physics and optimizer clipping."""

from __future__ import annotations

import argparse

from . import audit, development, evidence, speech_control
from .robot_data import ensure

MODELS = ("spatial_base", "cross_small", "cross_net", "stress_clip1", "stress_clip8")


def compare(left, right, split, sha, *, strict_device=True):
    """Order-sensitive training versus a mean-only refit. Match both draws and exposures."""
    same = ("config", "variant") if strict_device else ("config", "variant", "device")
    evidence.same_training(left, right, allow=same)
    (ma, a), (mb, b) = [audit.intervention("voice", k, split, sha[k]) for k in (left, right)]
    ensure(ma["world"] == mb["world"], "Room changed")
    rel = {"trained_mean": evidence.compare_voice(a, b)}
    for control in speech_control.METHODS[1:]:
        rel[control] = evidence.compare_voice(a, a, control)
    shear = [audit.panel(k, "shear", split, sha[k])[1] for k in (left, right)]
    physical = evidence.dynamics(*shear)
    paired = {}
    for source in ("soundact", "droid", "libero", "speech"):
        x, y = [audit.panel(k, source, split, sha[k])[1] for k in (left, right)]
        evidence.exact(x, y)
        if "all_cm" in x:
            paired[source + "_cm"] = evidence.compare(x["all_cm"], y["all_cm"], x["cluster"])
        else:
            evidence.exact(x, y, ("label",))
            paired[source + "_pp"] = evidence.compare(
                x["rank"] == 1, y["rank"] == 1, x["cluster"], scale=100
            )
    return dict(voice=rel, contact=physical, other=paired)


def run(write):
    audit.start()
    for tag in ("multimodal-development", "multimodal-interventions"):
        audit.verify_release(tag)
    raw = {k: development.pilot(k) for k in MODELS}
    sha = {k: v["fit"]["sha256"] for k, v in raw.items()}
    paired = compare("cross_small", "cross_net", "dev", sha)
    evidence.same_training("stress_clip1", "stress_clip8", allow=("clip",))
    clipping = {name: evidence.updates(name) for name in MODELS}
    imu = {
        name: evidence.wearable(name, "dev", False)[0]
        for name in ("reference_small", "cross_small")
    }
    result = dict(
        summary=development.summary(raw), paired=paired, steps=clipping, phone=imu, models=raw
    )
    evidence.publish("interventions", result, write)
    for k, v in result["summary"].items():
        print(k, *v.values(), round(raw[k]["microphones"]["full"]["cm"], 3))
    for part in ("other", "contact"):
        print(part, paired[part])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
