"""Three public sensor archives that do not participate in Fiber training."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import audit
from .download import fetch
from .robot_data import ensure

INDEX = audit.PAPER / "outside.json"
RAW = Path("sources/outside")
ROOT = Path("scratch/outside")
SOURCE = "https://archive.ics.uci.edu/static/public/"
FILES = {
    "house": (
        "374/appliances+energy+prediction",
        11979507,
        "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    ),
    "power": (
        "235/individual+household+electric+power+consumption",
        20640916,
        "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff",
    ),
    "air": (
        "501/beijing+multi+site+air+quality+data",
        8192212,
        "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4",
    ),
}
FIELDS = {
    "house": tuple(v for j in range(1, 9) for v in (f"T{j}", f"RH_{j}")),
    "power": (
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ),
    "air": ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"),
}
INTERVAL = {"house": 10, "power": 15, "air": 60}


def series(path, kind):
    with ZipFile(path) as data:
        if kind == "air":
            raw = data.read("PRSA2017_Data_20130301-20170228.zip")
            with ZipFile(io.BytesIO(raw)) as archive:
                files = sorted(p for p in archive.namelist() if p.endswith(".csv"))
                ensure(len(files) == 12, "Station count")
                for p in files:
                    station = Path(p).stem.split("_")[2]
                    ensure(station.isalpha(), "Invalid site name")
                    yield kind + "_" + station.lower(), archive.read(p)
        else:
            key = (
                "energydata_complete.csv" if kind == "house" else "household_power_consumption.txt"
            )
            yield kind, data.read(key)


def convert(raw, kind):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as csv

    fields = FIELDS[kind]
    dates = {
        "house": ("date",),
        "power": ("Date", "Time"),
        "air": ("year", "month", "day", "hour"),
    }[kind]
    columns = {**dict.fromkeys(dates, pa.string()), **dict.fromkeys(fields, pa.float64())}
    tab = csv.read_csv(
        pa.BufferReader(raw),
        parse_options=csv.ParseOptions(delimiter=";" if kind == "power" else ","),
        convert_options=csv.ConvertOptions(
            include_columns=list(columns), column_types=columns, null_values=["", "NA", "?"]
        ),
    )
    if kind == "house":
        stamp = pc.strptime(tab["date"], "%Y-%m-%d %H:%M:%S", unit="s")
    elif kind == "power":
        stamp = pc.strptime(
            pc.binary_join_element_wise(tab["Date"], tab["Time"], " "),
            "%d/%m/%Y %H:%M:%S",
            unit="s",
        )
    else:
        stamp = pc.strptime(
            pc.binary_join_element_wise(*(tab[k] for k in dates), "-"), "%Y-%m-%d-%H", unit="s"
        )
    minutes = 1 if kind == "power" else INTERVAL[kind]
    stamps = stamp.to_numpy().astype("datetime64[s]")
    ensure(
        len(stamps) == {"house": 19735, "power": 2075259, "air": 35064}[kind],
        "Unexpected series length",
    )
    ensure((np.diff(stamps) == np.timedelta64(minutes * 60, "s")).all(), "Nonuniform source clock")
    values = np.stack([tab[k].to_numpy() for k in fields], axis=-1)
    if kind == "power":
        # Disjoint consecutive quarter hours. An incomplete channel stays missing.
        keep = (len(values) // 15) * 15
        values = values[:keep].reshape(-1, 15, len(fields)).mean(1)
        stamps = stamps[14:keep:15]
    ensure(not np.isinf(values).any(), "Infinite measurement")
    return stamps, values


def bounds(n):
    return dict(prefix=(0, 2 * n // 5), dev=(2 * n // 5, 3 * n // 5), test=(3 * n // 5, n))


def normalize(x):
    prefix = x[: bounds(len(x))["prefix"][1]]
    mean = np.nanmean(prefix, axis=0)
    std = np.nanstd(prefix, axis=0)
    ensure(np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(), "No calibration")
    return ((x - mean) / std).astype("<f4")


def checksum(x):
    import hashlib

    # Missing is explicit, independent of NaN representation.
    h = hashlib.sha256(np.isnan(x).tobytes())
    h.update(np.nan_to_num(x).tobytes())
    return h.hexdigest()


def prepare(source=RAW, root=ROOT, write=False, download=False):
    root.mkdir(exist_ok=True, parents=True)
    index = {}
    for kind, (key, n, sha) in FILES.items():
        path = source / (key.split("/")[0] + ".zip")
        fetch((SOURCE + key + ".zip", path, n, sha), not download)
        for name, raw in series(path, kind):
            dates, values = convert(raw, kind)
            x = normalize(values)
            ensure(name not in index, "Duplicate source")
            index[name] = dict(
                archive=sha,
                kind=kind,
                channels=FIELDS[kind],
                minutes=INTERVAL[kind],
                shape=x.shape,
                first=str(dates[0]),
                last=str(dates[-1]),
                splits=bounds(len(x)),
                missing=np.isnan(x).sum(0).tolist(),
                sha256=checksum(x),
            )
            np.save(root / (name + ".npy"), x, allow_pickle=False)
            print(name, x.shape, int(np.isnan(x).sum()), flush=True)
    encoded = json.dumps(index, indent=2, allow_nan=False) + "\n"
    if write:
        with INDEX.open("x") as f:
            f.write(encoded)
    ensure(INDEX.read_text() == encoded, "Different source packing")


def load(name, root=ROOT):
    item = audit.record(INDEX)[name]
    x = np.load(root / (name + ".npy"), allow_pickle=False)
    ensure(
        x.dtype == np.dtype("<f4")
        and list(x.shape) == item["shape"]
        and checksum(x) == item["sha256"],
        "Series changed",
    )
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=RAW)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    prepare(a.source, a.output, a.write, a.download)
