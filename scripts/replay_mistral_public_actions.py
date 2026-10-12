"""Regenerate Mistral test scores and fixed-cap actions from public artifacts."""

from __future__ import annotations
import copy

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from typing import Mapping, Sequence


EXPECTED_ROWS = 18_000
EXPECTED_QUESTIONS = 6_000
ACTION_CAP = 900
METHODS = ("HGB_GBV_R", "HGB_ONLY_R", "GBV_ONLY_R")
SCORED_POLICIES = METHODS + tuple(method + "_FIXED_C1" for method in METHODS)
POLICIES = ("Keep",) + SCORED_POLICIES
DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")
RETRIEVERS = ("bm25", "dense", "hybrid")
REQUIRED_PUBLIC_FIELDS = {
    "position", "dataset", "retriever", "question_group_id",
    "pair_eligible", "eligible", "forced_keep_reason_code",
    "hgb_score", "gbv_F0", "gbv_F1", "gbv_margin",
    "HGB_GBV_R_features", "HGB_ONLY_R_features", "GBV_ONLY_R_features",
    "scores", "actions", "a0_em", "a1_em", "a0_f1", "a1_f1",
}


class ReplayError(RuntimeError):
    pass


def need(value: object, message: str) -> None:
    if not value:
        raise ReplayError(message)


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    need(type(value) is dict, "JSON_OBJECT")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for index, line in enumerate(f, 1):
            value = json.loads(line)
            need(type(value) is dict, f"JSONL_OBJECT:{index}")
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


def to_prelabel(public_rows: Sequence[Mapping], *,
                expected_rows: int = EXPECTED_ROWS,
                expected_questions: int = EXPECTED_QUESTIONS) -> list[dict]:
    need(len(public_rows) == expected_rows, "PUBLIC_TEST_ROW_COUNT")
    output = []
    groups: dict[tuple[str, str], set[str]] = {}
    for position, row in enumerate(public_rows):
        need(set(row) == REQUIRED_PUBLIC_FIELDS, "PUBLIC_TEST_SCHEMA")
        dataset, retriever = row["dataset"], row["retriever"]
        group_id = row["question_group_id"]
        need(row["position"] == position and dataset in DATASETS
             and retriever in RETRIEVERS and type(group_id) is str and group_id,
             "PUBLIC_TEST_IDENTITY")
        groups.setdefault((dataset, group_id), set()).add(retriever)
        reason_code = row["forced_keep_reason_code"]
        need(type(reason_code) is str and reason_code, "PUBLIC_REASON_CODE")
        feature_vectors = {method: row[method + "_features"] for method in METHODS}
        need(feature_vectors == {
            "HGB_GBV_R": [row["hgb_score"], row["gbv_margin"]],
            "HGB_ONLY_R": [row["hgb_score"]],
            "GBV_ONLY_R": [row["gbv_margin"]],
        }, "PUBLIC_FEATURE_BINDING")
        need(set(row["scores"]) == set(SCORED_POLICIES)
             and set(row["actions"]) == set(POLICIES), "PUBLIC_POLICY_SCHEMA")
        output.append({
            "dataset": dataset,
            "retriever": retriever,
            "sample_id": group_id,
            "position": position,
            "role": "test",
            "pair_eligible": row["pair_eligible"],
            "eligible": row["eligible"],
            "forced_keep_reason": None if reason_code == "NONE" else reason_code,
            "hgb_score": row["hgb_score"],
            "gbv_F0": row["gbv_F0"],
            "gbv_F1": row["gbv_F1"],
            "gbv_margin": row["gbv_margin"],
            "feature_vectors": feature_vectors,
            "source_bindings": {
                "hgb_signal_row_sha256": digest(["public", position, "hgb"]),
                "gbv_row_sha256": digest(["public", position, "gbv"]),
            },
        })
    need(len(groups) == expected_questions
         and all(values == set(RETRIEVERS) for values in groups.values()),
         "PUBLIC_TEST_SIBLINGS")
    return output


def anonymous_model_role_bindings(results, development_rows):
    """Bind role annotations to the actual anonymous eligible data, without fitting."""
    from src.arbitration.reader_development_tuning import key_hash
    keys = {'fit': set(), 'cal': set()}
    positives = {'fit': 0, 'cal': 0}
    for row in development_rows:
        need(row['role'] in keys and type(row['eligible']) is bool, 'PUBLIC_DEVELOPMENT_ROLES')
        if row['eligible']:
            key = (row['dataset'], row['retriever'], row['question_group_id'])
            need(key not in keys[row['role']], 'PUBLIC_ELIGIBLE_ROLE_UNIQUE')
            keys[row['role']].add(key)
            positives[row['role']] += int(row['a0_em'] == 0 and row['a1_em'] == 1)
    hashes = {role: key_hash(values) for role, values in keys.items()}
    bound = copy.deepcopy(results)
    for method in METHODS:
        for field in ('final_model', 'fixed_reference_model'):
            model = bound[method][field]
            for role in keys:
                n = len(keys[role]); positive = positives[role]
                need(model[role + '_rows'] == n
                     and model[role + '_class_counts'] == [n - positive, positive],
                     'PUBLIC_ELIGIBLE_ROLE_COUNTS')
                name = role + '_keys_sha256'
                need(model[name] in ('<PRIVATE_IDENTITY_BINDING>', hashes[role]),
                     'PUBLIC_IDENTITY_METADATA_SCOPE')
                model[name] = hashes[role]
    return bound


def run(bundle: Path, source_root: Path) -> dict:
    bundle = bundle.resolve(); source_root = source_root.resolve()
    verify_manifest(bundle)
    metadata = read_json(bundle / "RELEASE_METADATA.json")
    need(metadata.get("status") == "PASS_PUBLIC_MISTRAL_TEXT_FREE_REPRO_BUNDLE",
         "RELEASE_STATUS")
    public_rows = read_jsonl(bundle / "data/formal_test_numeric_rows.jsonl")
    prelabels = to_prelabel(public_rows)
    tuning_results = read_json(bundle / "data/tuning_results.json")
    need(set(tuning_results) == set(METHODS), "TUNING_METHODS")

    sys.path.insert(0, str(source_root))
    try:
        prediction = importlib.import_module("src.arbitration.reader_test_prediction")
        development = importlib.import_module("scripts.replay_mistral_public_tuning")
    finally:
        sys.path.pop(0)
    development_rows = read_jsonl(bundle / "data/development_numeric_rows.jsonl")
    development.assemble(development_rows)
    tuning_results = anonymous_model_role_bindings(tuning_results, development_rows)
    sealed = prediction.score_and_allocate(prelabels, tuning_results)
    need(sealed["N_all"] == EXPECTED_ROWS and sealed["action_cap"] == ACTION_CAP,
         "REPLAY_COUNTS")
    need(len(sealed["rows"]) == len(public_rows), "REPLAY_ROW_COUNT")
    for position, (actual, published) in enumerate(
        zip(sealed["rows"], public_rows, strict=True)
    ):
        need(actual["dataset"] == published["dataset"]
             and actual["retriever"] == published["retriever"]
             and actual["sample_id"] == published["question_group_id"]
             and actual["eligible"] == published["eligible"],
             f"REPLAY_IDENTITY:{position}")
        need(actual["scores"] == published["scores"], f"REPLAY_SCORES:{position}")
        need(actual["actions"] == published["actions"], f"REPLAY_ACTIONS:{position}")
        expected_reason = (None if published["forced_keep_reason_code"] == "NONE"
                           else published["forced_keep_reason_code"])
        need(actual["forced_keep_reason"] == expected_reason,
             f"REPLAY_REASON:{position}")
    need(sealed["replacement_counts"] == {
        "Keep": 0, **{policy: ACTION_CAP for policy in SCORED_POLICIES}
    }, "REPLAY_REPLACEMENT_COUNTS")
    return {
        "status": "PASS_EXACT_PUBLIC_MISTRAL_SCORE_AND_ACTION_REPLAY",
        "rows": EXPECTED_ROWS,
        "questions": EXPECTED_QUESTIONS,
        "eligible_rows": sealed["N_eligible"],
        "action_cap": sealed["action_cap"],
        "scores_exact": True,
        "actions_exact": True,
        "anonymous_role_hashes_derived_from_development_rows": True,
        "replacement_counts": sealed["replacement_counts"],
        "model_bindings": sealed["model_bindings"],
        "prediction_module_sha256": sha256(
            source_root / "src/arbitration/reader_test_prediction.py"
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
        print(json.dumps({"status": "FAIL_PUBLIC_MISTRAL_ACTION_REPLAY",
                          "error_type": type(exc).__name__,
                          "diagnostic": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
