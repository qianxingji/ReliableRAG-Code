"""Recompute the complete Mistral formal analysis from text-free public rows."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Iterable, Mapping, Sequence


EXPECTED_ROWS = 18_000
EXPECTED_GROUPS = 6_000
EXPECTED_DRAWS = 20_000
EXPECTED_SEED = 20_260_930
EXPECTED_CAP = 900
DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")
RETRIEVERS = ("bm25", "dense", "hybrid")
METHODS = ("HGB_GBV_R", "HGB_ONLY_R", "GBV_ONLY_R")
SCORED_POLICIES = METHODS + tuple(name + "_FIXED_C1" for name in METHODS)
POLICIES = ("Keep",) + SCORED_POLICIES


class ReplayError(RuntimeError):
    pass


def need(value: object, message: str) -> None:
    if not value:
        raise ReplayError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    need(type(value) is dict, "JSON_OBJECT:" + str(path))
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            value = json.loads(line)
            need(type(value) is dict, f"JSONL_OBJECT:{path}:{line_number}")
            rows.append(value)
    return rows


def verify_manifest(root: Path) -> None:
    manifest = read_json(root / "SHA256_MANIFEST.json")
    need(manifest.get("exact_recursive_coverage") is True, "MANIFEST_STATUS")
    expected = set()
    for item in manifest.get("files", []):
        path = (root / item["path"]).resolve()
        need(path.is_relative_to(root.resolve()) and path.is_file(), "MANIFEST_PATH")
        need(path.stat().st_size == item["size_bytes"]
             and sha256(path) == item["sha256"], "MANIFEST_MEMBER")
        expected.add(path)
    actual = {p.resolve() for p in root.rglob("*") if p.is_file()}
    need(actual == expected | {(root / "SHA256_MANIFEST.json").resolve()},
         "MANIFEST_COVERAGE")


def split_public_rows(rows: Sequence[Mapping], *,
                      expected_rows: int = EXPECTED_ROWS,
                      expected_groups: int = EXPECTED_GROUPS) -> tuple[list[dict], list[dict]]:
    need(len(rows) == expected_rows, "PUBLIC_ROW_COUNT")
    actions, outcomes = [], []
    identities = set()
    groups: dict[tuple[str, str], set[str]] = {}
    for position, row in enumerate(rows):
        need(row.get("position") == position, "PUBLIC_POSITION")
        dataset = row.get("dataset")
        retriever = row.get("retriever")
        group_id = row.get("question_group_id")
        need(dataset in DATASETS and retriever in RETRIEVERS
             and type(group_id) is str and group_id, "PUBLIC_IDENTITY")
        identity = (dataset, retriever, group_id)
        need(identity not in identities, "PUBLIC_IDENTITY_UNIQUE")
        identities.add(identity)
        groups.setdefault((dataset, group_id), set()).add(retriever)
        need(type(row.get("eligible")) is bool, "PUBLIC_ELIGIBILITY")
        reason_code = row.get("forced_keep_reason_code")
        need(type(reason_code) is str and reason_code, "PUBLIC_REASON_CODE")
        scores, policy_actions = row.get("scores"), row.get("actions")
        need(type(scores) is dict and set(scores) == set(SCORED_POLICIES),
             "PUBLIC_SCORES")
        need(type(policy_actions) is dict and set(policy_actions) == set(POLICIES),
             "PUBLIC_ACTIONS")
        actions.append({
            "dataset": dataset,
            "retriever": retriever,
            "sample_id": group_id,
            "eligible": row["eligible"],
            "scores": scores,
            "actions": policy_actions,
            "forced_keep_reason": None if reason_code == "NONE" else reason_code,
        })
        outcomes.append({
            "dataset": dataset,
            "retriever": retriever,
            "sample_id": group_id,
            "a0_em": row.get("a0_em"),
            "a1_em": row.get("a1_em"),
            "a0_f1": row.get("a0_f1"),
            "a1_f1": row.get("a1_f1"),
        })
    need(len(groups) == expected_groups
         and all(values == set(RETRIEVERS) for values in groups.values()),
         "PUBLIC_GROUP_SIBLINGS")
    return actions, outcomes


def exact_json(left: object, right: object, label: str) -> None:
    # Compare the stored JSON domain: tuples become arrays, without rounding
    # or tolerating any numeric change. Booleans remain distinct from integers.
    encode = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False, allow_nan=False)
    need(encode(left) == encode(right), "NUMERIC_REPLAY_MISMATCH:" + label)


def run(bundle: Path, source_root: Path) -> dict:
    bundle = bundle.resolve(); source_root = source_root.resolve()
    verify_manifest(bundle)
    metadata = read_json(bundle / "RELEASE_METADATA.json")
    need(metadata.get("status") == "PASS_PUBLIC_MISTRAL_TEXT_FREE_REPRO_BUNDLE",
         "RELEASE_STATUS")
    need(metadata.get("counts", {}).get("formal_test_rows") == EXPECTED_ROWS
         and metadata.get("counts", {}).get("formal_test_question_groups") == EXPECTED_GROUPS
         and metadata.get("counts", {}).get("bootstrap_draws") == EXPECTED_DRAWS,
         "RELEASE_COUNTS")
    rows = read_jsonl(bundle / "data/formal_test_numeric_rows.jsonl")
    actions, outcomes = split_public_rows(rows)

    sys.path.insert(0, str(source_root))
    try:
        math_module = importlib.import_module("scripts.mistral_test_analysis_math")
        storage_module = importlib.import_module("scripts.empirical_analysis_storage")
    finally:
        sys.path.pop(0)
    need(math_module.SEED == EXPECTED_SEED
         and math_module.DRAWS == EXPECTED_DRAWS,
         "SOURCE_ANALYSIS_CONSTANTS")
    panel = math_module.Panel(actions, outcomes)
    need(panel.n == EXPECTED_ROWS and len(panel.groups) == EXPECTED_GROUPS
         and panel.cap == EXPECTED_CAP, "REPLAY_PANEL")
    points = math_module.point_estimates(panel)
    exact_json(points, read_json(bundle / "analysis/POINT_ESTIMATES.json"),
               "POINT_ESTIMATES")

    records = []
    with tempfile.TemporaryDirectory(prefix="reliablerag-mistral-replay-") as directory:
        temporary = Path(directory)
        writer = storage_module.BootstrapWriter(
            temporary, groups=EXPECTED_GROUPS, draws=EXPECTED_DRAWS,
            questions_per_dataset=2_000,
        )
        for draw, weights in enumerate(math_module.question_weights(panel)):
            record = math_module.draw_record(panel, weights, draw)
            writer.append(weights, record)
            records.append(record)
        writer.close()
        interval_report = math_module.intervals(panel, records)
        exact_json(interval_report, read_json(bundle / "analysis/INTERVALS.json"),
                   "INTERVALS")
        exact_json(writer.summary(), read_json(bundle / "analysis/BOOTSTRAP_STORAGE.json"),
                   "BOOTSTRAP_STORAGE")
        replay_hashes = {
            name: sha256(temporary / name)
            for name in ("BOOTSTRAP_DRAWS.jsonl", "BOOTSTRAP_QUESTION_WEIGHTS.u16le")
        }
        for name, digest in replay_hashes.items():
            need(digest == sha256(bundle / "analysis" / name),
                 "BOOTSTRAP_FILE_MISMATCH:" + name)

    return {
        "status": "PASS_EXACT_PUBLIC_MISTRAL_ANALYSIS_REPLAY",
        "rows": panel.n,
        "question_groups": len(panel.groups),
        "action_cap": panel.cap,
        "bootstrap_draws": len(records),
        "bootstrap_seed": EXPECTED_SEED,
        "point_estimates_exact": True,
        "intervals_exact": True,
        "bootstrap_files_exact": True,
        "analysis_module_sha256": sha256(
            source_root / "scripts/mistral_test_analysis_math.py"
        ),
        "storage_module_sha256": sha256(
            source_root / "scripts/empirical_analysis_storage.py"
        ),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        result = run(args.bundle, args.source_root)
    except Exception as exc:
        print(json.dumps({"status": "FAIL_PUBLIC_MISTRAL_ANALYSIS_REPLAY",
                          "error_type": type(exc).__name__,
                          "diagnostic": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
