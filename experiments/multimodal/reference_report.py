"""Check the frozen reference decisions without raw sensor readings."""

import argparse
from dataclasses import asdict

import numpy as np
import torch

from fiberjepa.agreement import Agreement
from fiberjepa.reference import AgreementReference

from . import agreement_report as original
from . import audit, contrasts, tables
from . import reference_eval as ev
from . import relation_report as history
from .download import digest
from .robot_data import ensure

OUTPUT = tables.FOLDER / "reference.json"


def read(condition):
    file = ev.OUT / (condition + ".npz")
    actual = audit.record(file.with_suffix(".json"))
    ensure(actual == ev.signature(file, condition), "Score receipt")
    fields = audit.arrays(file)
    y = fields.pop("prediction")
    planned = ev.layout(condition)
    ensure(
        set(fields) == set(planned)
        and all(
            np.array_equal(v, planned[k]) and v.dtype == planned[k].dtype for k, v in fields.items()
        ),
        "Sample mismatch",
    )
    ensure(
        y.shape == (len(fields["row"]), 1 if condition == "support" else 4, 4)
        and y.dtype == np.float32,
        "Score shape",
    )
    return y, fields, actual


def calibration(labels, y):
    return AgreementReference.fit(Agreement(tuple(labels), torch.from_numpy(y)))


def outcomes(selected):
    correct = selected[:, 1:] == np.arange(1, selected.shape[1])
    clean = selected[:, 0] == 0
    located = correct.mean(1)
    return dict(
        balanced=(clean + located) / 2,
        clean=clean,
        located=located,
        flagged=(selected[:, 1:] != 0).mean(1),
        specific=correct.mean(0),
    )


def summary(x, labels):
    return {
        **{k: float(x[k].mean()) for k in ("balanced", "clean", "located", "flagged")},
        "sensors": dict(zip(labels[1:], x["specific"].tolist(), strict=True)),
    }


def compare(ref, y, pairs, *, draws=contrasts.DRAWS):
    ensure(
        y.ndim == 3 and y.shape[1:] == (len(ref.labels),) * 2 and len(y) == len(pairs),
        "Expected all replacements",
    )
    values = Agreement(ref.labels, torch.from_numpy(y.reshape(-1, y.shape[2])))
    changed = ref.decide(values).numpy().reshape(y.shape[:2])
    current = y.argmax(2)
    ensure(np.all((changed == 0) | (changed == current)), "Changed identity")
    a, b = outcomes(changed), outcomes(current)

    def grouped(x):
        return x["balanced"].reshape(len(np.unique(pairs)), -1).mean(1)

    contrasts_by_name = {
        k: contrasts.Pair(a[k], b[k], scale=100)
        for k in ("balanced", "clean", "located", "flagged")
    }
    contrasts_by_name["vs_accept"] = contrasts.Pair(a["balanced"], np.full(len(y), 0.5), scale=100)
    result = dict(
        rows=len(pairs),
        pairs=len(np.unique(pairs)),
        ties=int((((y == y.max(2, keepdims=True)).sum(2)) > 1).sum()),
        original=summary(b, ref.labels),
        reference=summary(a, ref.labels),
        changes=contrasts.paired(contrasts_by_name, pairs, draws=draws),
    )
    return result, grouped(a), grouped(b)


def new():
    ev.scenes.check(audit.record(ev.scenes.INDEX))
    support, plan, info = read("support")
    ref = calibration(ev.LABELS, support[:, 0])
    outcomes = {}
    for condition in ev.CONDITIONS[1:]:
        y, fields, meta = read(condition)
        ensure(
            not np.intersect1d(plan["scene"], fields["scene"]).size
            and not np.intersect1d(plan["episode"], fields["episode"]).size,
            "Calibration leak",
        )
        report, _, _ = compare(ref, y, fields["pair"])
        outcomes[condition] = dict(
            **report,
            unique_origins=len(set(fields["row"])),
            scenes=len(set(fields["scene"])),
            episodes=len(set(fields["episode"])),
            receipt=meta,
        )
    return dict(support=info, rule=asdict(ref), conditions=outcomes, index=digest(ev.scenes.INDEX))


def past(source, part):
    prior = history.first.PREFIX + "_predictive"
    standard = history.lock.reference()[prior]
    original.ledger(source, part, prior, standard)
    fields = audit.arrays(history.first.ROOT / prior / part / (source + ".npz"))
    check = audit.record(ev.fit.REGISTRY)[ev.NAME]
    y = history.inspect(part, source, ev.NAME, check, fields)
    return ("consistent", *standard["training"][source]["names"]), fields, y


def previous():
    reports = {}
    calibrated, baseline = {}, {}
    for source in ev.data.DOMAINS:
        labels, fields, dev = past(source, "dev")
        first = np.unique(fields["episode"], return_index=True)[1]
        ref = calibration(labels, dev[first, 0])
        names, fields, test = past(source, "test")
        ensure(labels == names, "Layout changed")
        result, calibrated[source], baseline[source] = compare(ref, test, fields["pair"])
        reports[source] = dict(rule=asdict(ref), **result)
    macro = {
        tag: float(np.mean([r[tag]["balanced"] for r in reports.values()]))
        for tag in ("reference", "original")
    }
    return dict(
        sources=reports, macro=macro, delta=original.compare(ev.data.DOMAINS, calibrated, baseline)
    )


def run(write=False):
    audit.start()
    fresh = new()
    for k, r in fresh["conditions"].items():
        print(
            k,
            *[
                tuple(round(100 * v[c], 2) for c in ("balanced", "clean", "located", "flagged"))
                for v in (r["original"], r["reference"])
            ],
            r["changes"]["balanced"]["ci95"],
            flush=True,
        )
    past_results = previous()
    print(past_results["macro"], past_results["delta"]["ci95"])
    tables.setfile(OUTPUT, dict(fresh=fresh, recheck=past_results), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
