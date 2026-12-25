"""Stage the original predictor checkpoints for local use or GitHub Releases."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
V4J_SHA256 = "e40e83b08a29d8fce7e100cb9ffe47b2fec6f6ca5c2b407dbf51e5c8617109e6"
V4B_SHA256 = "7e51cbf598f6ba30e1d13c5efaf73248176c1cb65b5adda675566e995f920ec2"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Checkpoint digest mismatch for {path}: expected {expected}, got {actual}")


def stage(source: Path, destination: Path, expected: str) -> None:
    if destination.is_symlink():
        raise ValueError(f"Choose a regular destination file: {destination}")
    if destination.exists():
        verify(source, expected)
        verify(destination, expected)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        pending = Path(temporary) / destination.name
        shutil.copyfile(source, pending)
        verify(pending, expected)
        try:
            destination.hardlink_to(pending)
        except FileExistsError:
            if destination.is_symlink():
                raise ValueError(f"Choose a regular destination file: {destination}")
            verify(destination, expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4j", required=True, type=Path, help="Original V4J epoch-1 best.pt")
    parser.add_argument("--v4b", type=Path, help="Optional original V4B epoch-3 best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    jobs = [(args.v4j, "v4j-epoch1-best.pt", V4J_SHA256)]
    if args.v4b is not None:
        jobs.append((args.v4b, "v4b-epoch3-best.pt", V4B_SHA256))

    for source, _, expected in jobs:
        verify(source, expected)

    for source, name, expected in jobs:
        path = args.out / name
        stage(source, path, expected)
        print(f"{expected}  {path}")


if __name__ == "__main__":
    main()
