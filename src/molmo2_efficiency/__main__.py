"""Run one local image/question through one or more BF16 retention settings."""

import argparse
import json
from pathlib import Path

from .pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--weight", type=Path, help="Original V4J epoch-one best.pt")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--question", required=True)
    parser.add_argument("--rates", type=int, nargs="+", default=[100])
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if any(rate < 100 for rate in args.rates) and args.weight is None:
        parser.error("--weight is required for retention below 100%")
    if len(set(args.rates)) != len(args.rates) or any(not 1 <= r <= 100 for r in args.rates):
        parser.error("--rates must be unique integers from 1 to 100")
    runner = Pipeline.from_local(args.model_dir, args.weight, args.device)
    prepared = runner.prepare(args.image, args.question, args.rates)
    for prompt, info in prepared.values():
        output = runner.generate_prepared(prompt, info)
        print(json.dumps(output, ensure_ascii=True))


if __name__ == "__main__":
    main()
