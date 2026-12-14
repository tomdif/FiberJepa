"""How often can the learner take a useful action before knowing the whole plan?"""

from __future__ import annotations

import argparse

import numpy as np

from fiberjepa import switch_readout as voting
from fiberjepa import switch_vision as camera

from . import ambiguity as study
from . import analysis, reference
from . import event_report as measure
from . import protocol as p


def summary(a, b, mode, private=False):
    v, w = study.evidence(a, mode), study.evidence(b, mode)
    left, right = a[1], b[1]
    align = camera.correspondence(left.pose, right.pose)
    rows = []
    for u, h in zip(a[4], b[4], strict=True):
        i, j = u[: len(h)], h[: len(u)]
        x, y = v[i], w[j]
        plan, common, unique = voting.common_actions(left, right, x, y, align)
        planned, shared = [t[:, a[2]] for t in (plan, common)]
        truth = a[5]["truth"][i, 1] ^ b[5]["truth"][j, 1]
        if private:
            truth = truth[:, np.argsort(a[2])]
            planned, shared = plan, common
        base = measure.outcomes(truth, planned)
        action = measure.outcomes(truth, shared)
        # No common press and an unknown board is a deferral. If the
        # solution is known and empty, stopping is still a decision.
        use = unique | shared.any(-1)
        rows.append(np.column_stack([use, base["first"], action["first"] & use, base["exact"]]))
    count = np.stack([np.r_[len(r), r.sum(0), (r[:, 0] & r[:, 1]).sum()] for r in rows])
    n, given, before, after, exact, paired = map(int, count.sum(0))
    # The paired answer rate counts each deferral as failure, preventing
    # a policy that always abstains from inflating its primary measure.
    diff = measure.compare(count[:, [0, 3]], count[:, [0, 2]])
    return dict(
        questions=n,
        decisions=given,
        all_guess=before,
        all_common=after,
        all_exact=exact,
        guess_answered=paired,
        common_answered=after,
        primary=diff,
        by_pair=count.tolist(),
    )


def run(write=False):
    out = {"source": study.check(), "seed": measure.SEED, "draws": measure.DRAWS, "streams": {}}
    for rule in study.READS:
        a, b = study.inputs("blind", rule)
        for mode in study.BASE:
            stats = summary(a, b, mode)
            observed = study.sensitivity(a, b, mode)
            p.check(
                stats["all_common"] == observed["first_correct"]
                and stats["decisions"] == observed["first_decisions"],
                "Inconsistent readout",
            )
            print(
                rule,
                mode,
                stats["decisions"],
                stats["guess_answered"],
                stats["all_common"],
                stats["primary"],
            )
            stats["private"] = summary(a, b, mode, private=True)
            out["streams"][rule + "_" + mode] = stats
    analysis.save(reference.DIR / "partial.json", out, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(q.parse_args().write)
