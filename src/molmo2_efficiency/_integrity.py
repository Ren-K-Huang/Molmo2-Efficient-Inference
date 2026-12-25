"""Conventions shared with the frozen inference reference."""

import hashlib
import json



def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def hashfile(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(x):
    return hashlib.sha256(
        json.dumps(
            x,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf8")
    ).hexdigest()
