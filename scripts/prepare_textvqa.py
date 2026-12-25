"""Rebuild the byte-identical historical TextVQA manifests from official val data.

The maintainer exports a compact recipe once from the original manifests.
Other users reconstruct the files with the recipe and their local dataset.
Only Python's standard library is required; no model or GPU is loaded.
"""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import ntpath
from pathlib import Path
import random
import re
import sys

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "src" / "molmo2_efficiency"
sys.path.insert(0, str(PKG.parent))
from molmo2_efficiency._integrity import check, digest, hashfile

PROTOCOL = PKG / "benchmark" / "protocol.json"
REFERENCE = PKG / "training" / "reference.json"
DEFAULT_RECIPE = REPO / "manifests" / "textvqa_recipe.json"
FORMAT = "molmo2_textvqa_exact_recipe_v1"
DEFAULT_HISTORICAL_ROOT = r"D:\molmo2_workspace\code\molmo2\text_vqa\train_images\train_images"
NAMES = ("dev_200.jsonl", "holdout_1000.jsonl")
FIELDS = {"question_id", "image_id", "question", "answers", "split", "image_path"}
OPTIONAL = {"official_question_id"}
IMAGE_FILE = re.compile(r"[A-Za-z0-9_-]+\.(?:jpg|jpeg|png|webp)", re.I)
SHA = re.compile(r"[a-f0-9]{64}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def encode_rows(rows):
    # Exact serialization used by the original V3 manifest writer.
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for r in rows).encode("utf-8")


def pins():
    return read_json(PROTOCOL), read_json(REFERENCE)


def expected_sha(lock):
    return {NAMES[0]: lock["historical_settings"]["manifest"],
            NAMES[1]: lock["cohort"]["manifest_sha"]}


def uid(value):
    check(type(value) in (str, int) and str(value).strip(), "Invalid annotation ID")
    return str(value).strip()


def check_text(row):
    check(isinstance(row["question"], str) and row["question"].strip(),
          "Invalid question")
    check(isinstance(row["answers"], list) and len(row["answers"]) == 10
          and all(isinstance(a, str) for a in row["answers"]), "Expected ten string answers")


def canonical(text):
    return " ".join(text.split()).casefold()


def signature(row):
    return (row["image_id"].casefold(), canonical(row["question"]),
            tuple(sorted(Counter(map(canonical, row["answers"])).items())))


def official_annotations(path):
    doc = read_json(path)
    rows = doc["data"] if isinstance(doc, dict) else doc
    check(isinstance(rows, list) and len(rows) == 5000,
          "Expected the 5,000 official TextVQA 0.5.1 validation annotations")
    by_id, by_signature = {}, defaultdict(list)
    for row in rows:
        check(row["set_name"] in ("val", "validation"), "Non-validation annotation")
        check_text(row)
        r = {**row, "question_id": uid(row["question_id"]), "image_id": uid(row["image_id"])}
        check(r["question_id"] not in by_id, "Duplicate official question ID")
        by_id[r["question_id"]] = r
        by_signature[signature(r)].append(r)
    return by_id, by_signature


def historical_path(root, separator, filename):
    check(separator in ("\\", "/"), "Invalid historical path separator")
    check(isinstance(filename, str) and IMAGE_FILE.fullmatch(filename), "Unsafe image filename")
    return root.rstrip("\\/") + separator + filename


def path_parts(row, historical_root):
    path = row["image_path"]
    filename = ntpath.basename(path)
    check(IMAGE_FILE.fullmatch(filename) and Path(filename).stem.casefold() == row["image_id"].casefold(),
          f"Unexpected historical image name for {row['question_id']}")
    separator = path[len(path) - len(filename) - 1]
    check(historical_path(historical_root, separator, filename) == path,
          f"Historical root differs for {row['question_id']}: {ntpath.dirname(path)}. "
          "Specify --historical-image-root using the exact original string.")
    return separator, filename


def text_edits(source, target):
    """Only preserve legacy spelling/case/whitespace differences, never change meaning."""
    check(canonical(source) == canonical(target), "Annotation text differs")
    return [[i, j, target[k:l]] for op, i, j, k, l in
            SequenceMatcher(None, source, target, autojunk=False).get_opcodes() if op != "equal"]


def apply_edits(source, edits):
    cursor = 0
    pieces = []
    for start, end, replacement in edits:
        check(type(start) is int and type(end) is int and cursor <= start <= end <= len(source)
              and isinstance(replacement, str), "Invalid text edit")
        pieces.extend((source[cursor:start], replacement))
        cursor = end
    result = "".join(pieces) + source[cursor:]
    check(canonical(source) == canonical(result), "Recipe would alter annotation meaning")
    return result


def make_entry(row, official, historical_root):
    check(set(row) >= FIELDS and set(row) <= FIELDS | OPTIONAL and row["split"] == "val",
          "Unsupported historical manifest row schema")
    check_text(row)
    check(isinstance(row["question_id"], str) and isinstance(row["image_id"], str),
          "Historical IDs must be strings")
    check(signature(row) == signature(official), f"Official annotation differs: {row['question_id']}")
    sep, name = path_parts(row, historical_root)
    unused = set(range(10))
    mapping = []
    for answer in row["answers"]:
        candidates = [i for i in sorted(unused) if canonical(official["answers"][i]) == canonical(answer)]
        check(candidates, "Answer multiset differs")
        i = next((i for i in candidates if official["answers"][i] == answer), candidates[0])
        unused.remove(i)
        mapping.append([i, text_edits(official["answers"][i], answer)])
    entry = dict(qid=row["question_id"], iid=row["image_id"], official_id=official["question_id"],
                 filename=name, separator=sep, fields=list(row),
                 question_edits=text_edits(official["question"], row["question"]),
                 answer_map=mapping)
    if "official_question_id" in row:
        check(row["official_question_id"] == official["question_id"], "Official ID mapping differs")
    return entry


def bind_official(row, by_id, by_signature):
    # None::N is an internal V2 ID, not an index into official annotations.
    qid = row["question_id"]
    official_id = row.get("official_question_id", qid if not qid.startswith("None::") else None)
    if official_id is not None:
        check(official_id in by_id, f"Missing official validation ID: {official_id}")
        return by_id[official_id]
    candidates = by_signature[signature(row)]
    check(candidates, f"No matching official validation annotation: {qid}")
    # Equivalent duplicates are disambiguated deterministically; final byte hashes are mandatory.
    return sorted(candidates, key=lambda r: (
        r["question"] != row["question"], r["answers"] != row["answers"], r["question_id"]))[0]


def rebuild_entry(entry, by_id, historical_root):
    official = by_id[entry["official_id"]]
    check(entry["iid"].casefold() == official["image_id"].casefold(), "Official image ID differs")
    check(Path(entry["filename"]).stem.casefold() == entry["iid"].casefold(), "Recipe image ID differs")
    if not entry["qid"].startswith("None::"):
        check(entry["qid"] == official["question_id"], "Official holdout QA ID differs")
    order = [item[0] for item in entry["answer_map"]]
    check(sorted(order) == list(range(10)) and all(type(i) is int for i in order),
          "Answer map must be a permutation")
    fields = entry["fields"]
    check(len(fields) == len(set(fields)) and FIELDS <= set(fields) <= FIELDS | OPTIONAL,
          "Invalid historical row fields")
    row = dict(question_id=entry["qid"], image_id=entry["iid"],
               question=apply_edits(official["question"], entry["question_edits"]),
               answers=[apply_edits(official["answers"][i], edits) for i, edits in entry["answer_map"]],
               split="val", image_path=historical_path(historical_root, entry["separator"], entry["filename"]),
               official_question_id=official["question_id"])
    return {key: row[key] for key in fields}


def validated_cohorts(dev, holdout, lock, ref):
    check(len(dev) == 200 and len(holdout) == 1000, "Unexpected historical cohort sizes")
    for rows in (dev, holdout):
        check(len({r["question_id"] for r in rows}) == len(rows), "Duplicate historical QA ID")
        for r in rows:
            check(r["split"] == "val", "Non-validation manifest row")
            check_text(r)
    dev_map = {r["question_id"]: r for r in dev}
    ordered = [dev_map[h["qid"]] for h in ref["dev_rows"]]
    check(all(r["image_id"] == h["image"] for r, h in zip(ordered, ref["dev_rows"], strict=True)),
          "Historical Dev image identity differs")
    check(not {r["image_id"].casefold() for r in holdout}
          & {r["image_id"].casefold() for r in ordered}, "Dev/Holdout image overlap")
    shuffled = list(holdout)
    random.Random(20261224 + 600).shuffle(shuffled)
    check(digest([r["question_id"] for r in shuffled[:500]]) == lock["first500_order_sha"],
          "First Holdout_500 order differs")
    check([r["question_id"] for r in shuffled[500:]] == lock["cohort"]["qaids"],
          "Second Holdout_500 order differs")
    return ordered, shuffled[500:]


def verify_images(dev, holdout, root, lock, ref):
    ordered, evaluated = validated_cohorts(dev, holdout, lock, ref)
    # Check availability of all manifest images, but hash only the pinned Dev/evaluated cohorts.
    paths = {}
    for r in dev + holdout:
        filename = ntpath.basename(r["image_path"])
        check(IMAGE_FILE.fullmatch(filename) and Path(filename).stem.casefold() == r["image_id"].casefold(),
              "Invalid historical image filename")
        path = root / filename
        check(path.is_file() and path.stat().st_size > 0, f"Missing image: {path}")
        old = paths.setdefault(r["image_id"], path)
        check(old == path, f"Ambiguous historical image: {r['image_id']}")
    seen = {}
    def hashes(rows):
        result = {}
        for r in rows:
            iid = r["image_id"]
            if iid not in seen:
                seen[iid] = hashfile(paths[iid])
            result[iid] = seen[iid]
        return result
    dev_hashes = hashes(ordered)
    check(dev_hashes == ref["dev_image_sha"] and digest(dev_hashes) == lock["historical_settings"]["images"],
          "Historical Dev image bytes differ")
    hold_hashes = hashes(evaluated)
    check(digest(hold_hashes) == lock["cohort"]["images"], "Historical Holdout_500 image bytes differ")
    return dict(dev_qa=len(ordered), holdout_pool_qa=len(holdout), evaluated_qa=len(evaluated),
                dev_images=len(dev_hashes), evaluated_images=len(hold_hashes),
                dev_images_sha256=digest(dev_hashes), evaluated_images_sha256=digest(hold_hashes),
                evaluated_order_sha256=digest([r["question_id"] for r in evaluated]))


def rebuild(recipe, by_id, lock):
    check(recipe["format"] == FORMAT and recipe["manifest_sha256"] == expected_sha(lock),
          "Recipe identity differs from the pinned release")
    check(set(recipe["entries"]) == set(NAMES), "Unexpected recipe manifest files")
    root = recipe["historical_image_root"]
    check(isinstance(root, str) and root and "\n" not in root and "\r" not in root,
          "Invalid historical root")
    result = {}
    for name in NAMES:
        rows = [rebuild_entry(e, by_id, root) for e in recipe["entries"][name]]
        raw = encode_rows(rows)
        check(hashlib.sha256(raw).hexdigest() == expected_sha(lock)[name],
              f"Exact historical manifest SHA-256 differs: {name}. No output written.")
        result[name] = (rows, raw)
    return result


def write_new_files(files):
    # Preflight every target before writing. Existing identical files are reusable.
    for path, raw in files.items():
        if path.exists():
            check(path.is_file() and path.read_bytes() == raw, f"Refusing to overwrite different file: {path}")
    for path, raw in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(raw)


def export_recipe(args):
    lock, ref = pins()
    original = {NAMES[0]: args.dev_manifest, NAMES[1]: args.holdout_manifest}
    # Byte identity is checked before deriving any public mapping from local data.
    for name, path in original.items():
        check(hashfile(path) == expected_sha(lock)[name], f"Not the pinned original manifest: {path}")
    rows = {name: read_rows(path) for name, path in original.items()}
    summary = verify_images(rows[NAMES[0]], rows[NAMES[1]], args.image_root, lock, ref)
    by_id, by_sig = official_annotations(args.annotations)
    entries = {name: [make_entry(r, bind_official(r, by_id, by_sig), args.historical_image_root)
                      for r in rows[name]] for name in NAMES}
    recipe = dict(format=FORMAT, dataset="TextVQA 0.5.1 validation",
                  historical_image_root=args.historical_image_root,
                  manifest_sha256=expected_sha(lock), annotation_file_sha256=hashfile(args.annotations),
                  entries=entries)
    rebuilt = rebuild(recipe, by_id, lock)
    for name, path in original.items():
        check(rebuilt[name][1] == path.read_bytes(), f"Original bytes not reconstructed: {name}")
    out = (json.dumps(recipe, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_new_files({args.recipe: out})
    print("PASS: both historical manifest files reconstructed byte for byte.")
    print(json.dumps(summary, indent=2))
    print(f"Publish recipe: {args.recipe}")


def prepare(args):
    lock, ref = pins()
    recipe = read_json(args.recipe)
    by_id, _ = official_annotations(args.annotations)
    data = rebuild(recipe, by_id, lock)
    summary = verify_images(data[NAMES[0]][0], data[NAMES[1]][0], args.image_root, lock, ref)
    # The audit records actual identities, not the user's local image or model paths.
    audit = dict(status="PASS", format=FORMAT, manifest_sha256=expected_sha(lock),
                 recipe_sha256=hashfile(args.recipe), annotation_file_sha256=hashfile(args.annotations),
                 **summary)
    files = {args.output_dir / name: data[name][1] for name in NAMES}
    files[args.output_dir / "dataset_audit.json"] = (json.dumps(audit, indent=2) + "\n").encode("utf-8")
    write_new_files(files)
    print(json.dumps(audit, indent=2))
    print(f"PASS: exact manifests ready at {args.output_dir}. Use --image-root for inference.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    export = subs.add_parser("export", help="Maintainer: export the historical reconstruction recipe once")
    build = subs.add_parser("prepare", help="User: rebuild and audit exact manifests")
    for sub in (export, build):
        sub.add_argument("--annotations", required=True, type=Path, help="TextVQA_0.5.1_val.json")
        sub.add_argument("--image-root", required=True, type=Path, help="Local directory of original images")
        sub.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    export.add_argument("--dev-manifest", required=True, type=Path)
    export.add_argument("--holdout-manifest", required=True, type=Path)
    export.add_argument("--historical-image-root", default=DEFAULT_HISTORICAL_ROOT,
                        help="Literal path in the historical JSONL (not a local image lookup path)")
    build.add_argument("--output-dir", type=Path, default=REPO / "data" / "textvqa")
    args = parser.parse_args(argv)
    try:
        (export_recipe if args.mode == "export" else prepare)(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
