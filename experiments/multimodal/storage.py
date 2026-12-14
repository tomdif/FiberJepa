"""Optional on-disk media arrays. Only selected images and audio cross to the accelerator."""

from __future__ import annotations

import os
import tempfile
import zlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .robot_data import ensure

MEDIA = frozenset(("rgb", "wrist", "audio", "target"))
CHUNK = 4 * 1024**2


def copy_crc(src, dest=None):
    crc = 0
    while data := src.read(CHUNK):
        crc = zlib.crc32(data, crc)
        if dest is not None:
            dest.write(data)
    return crc


def member(pack, key, cache, checksum):
    """The caller verifies the entire pack digest. Validate reused files against its ZIP directory."""
    ensure(
        key in MEDIA and len(checksum) == 64 and all(c in "0123456789abcdef" for c in checksum),
        "Cache identifier",
    )
    folder = Path(cache) / checksum
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (key + ".npy")
    with ZipFile(pack) as bundle:
        entry = bundle.getinfo(file.name)
        if file.exists():
            ensure(
                file.is_file() and not file.is_symlink() and file.stat().st_size == entry.file_size,
                "Media cache length",
            )
            with file.open("rb") as source:
                ensure(copy_crc(source) == entry.CRC, "Media cache checksum")
        else:
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=folder, delete=False) as target:
                    temporary = Path(target.name)
                    with bundle.open(entry) as source:
                        crc = copy_crc(source, target)
                    ensure(
                        target.tell() == entry.file_size and crc == entry.CRC,
                        "Unpacked media checksum",
                    )
                os.replace(temporary, file)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    # Copy-on-write allows a safe PyTorch view. Training never mutates this storage.
    result = np.load(file, mmap_mode="c", allow_pickle=False)
    ensure(result.dtype == np.uint8 and result.flags.c_contiguous, "Expected contiguous byte media")
    return result


def open_arrays(path, checksum, cache=None):
    with np.load(path, allow_pickle=False) as f:
        return {
            k: member(path, k, cache, checksum) if cache is not None and k in MEDIA else f[k]
            for k in f.files
        }


def tensors(raw, device):
    return {
        k: torch.from_numpy(v).to("cpu" if isinstance(v, np.memmap) else device)
        for k, v in raw.items()
    }


def select(x, index):
    if x.device == index.device:
        return x.index_select(0, index)
    ensure(x.device.type == "cpu", "Unknown array placement")
    return x.index_select(0, index.cpu()).to(index.device)
