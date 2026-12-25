"""Training artifact IO and synchronized diagnostic timing."""

import csv
import hashlib
import json
import os
import time
from contextlib import contextmanager

import numpy as np
import torch

from .._integrity import digest, hashfile as sha


def tensor_hash(t):
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()


def atomic_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path, data):
    atomic_text(
        path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


@contextmanager
def output_lock(root, filename="stage3.lock"):
    """OS releases the lock even on a process crash. Keep the lock file."""
    path = root / filename
    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as e:
                raise RuntimeError("Training output is locked by another process") from e
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                raise RuntimeError("Training output is locked by another process") from e
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def now(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def reset(dev):
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def memory(dev):
    if dev.type != "cuda":
        return dict(peak_allocated_MiB=None, peak_reserved_MiB=None)
    return dict(
        peak_allocated_MiB=torch.cuda.max_memory_allocated(dev) / 2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved(dev) / 2**20,
    )


def csvwrite(file, rows):
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, file)


def avg(rows):
    return {
        k: float(np.mean(x))
        if (x := [r[k] for r in rows if r[k] is not None])
        else None
        for k in rows[0]
    }


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def save_pt(path, value):
    tmp = path.with_suffix(".pt.tmp")
    with tmp.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
