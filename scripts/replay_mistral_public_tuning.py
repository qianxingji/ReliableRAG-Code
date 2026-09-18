"""Refit all three Mistral reader heads from anonymous public development rows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib
import json
from pathlib import Path
import sys
from typing import Mapping, Sequence


EXPECTED_ROWS = 13_500
EXPECTED_FIT = 10_800
EXPECTED_CAL = 2_700
EXPECTED_GROUPS = 4_500
METHODS = ("HGB_GBV_R", "HGB_ONLY_R", "GBV_ONLY_R")
WIDTHS = {"HGB_GBV_R": 2, "HGB_ONLY_R": 1, "GBV_ONLY_R": 1}
DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")
RETRIEVERS = ("bm25", "dense", "hybrid")
PUBLIC_FIELDS = {
    "position", "dataset", "retriever", "question_group_id", "role", "cv_fold",
    "pair_eligible", "eligible", "forced_keep_reason_code", "hgb_score",
    "gbv_F0", "gbv_F1", "gbv_margin", "HGB_GBV_R_features",
    "HGB_ONLY_R_features", "GBV_ONLY_R_features", "a0_em", "a1_em",
    "a0_f1", "a1_f1",
}
IDENTITY_HASH_FIELDS = {
    "fit_keys_sha256", "cal_keys_sha256", "train_keys_sha256",
    "validation_keys_sha256",
}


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


def assemble(rows: Sequence[dict], *, expected_rows: int = EXPECTED_ROWS,
             expected_fit: int = EXPECTED_FIT,
             expected_cal: int = EXPECTED_CAL,
             expected_groups: int = EXPECTED_GROUPS):
    need(len(rows) == expected_rows, "DEVELOPMENT_ROW_COUNT")
    features = {method: {} for method in METHODS}
    outcomes = {}
    parts = {"fit": set(), "cal": set()}
    fold_by_key = {}
    group_retrievers: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_roles: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_folds: dict[tuple[str, str], set[int | None]] = defaultdict(set)
    for position, row in enumerate(rows):
        need(set(row) == PUBLIC_FIELDS, "PUBLIC_DEVELOPMENT_SCHEMA")
        need(row["position"] == position and row["dataset"] in DATASETS
             and row["retriever"] in RETRIEVERS
             and type(row["question_group_id"]) is str
             and row["role"] in {"fit", "cal"}, "PUBLIC_DEVELOPMENT_IDENTITY")
        key = (row["dataset"], row["retriever"], row["question_group_id"])
        need(key not in outcomes, "PUBLIC_DEVELOPMENT_UNIQUE")
        fold = row["cv_fold"]
        need((row["role"] == "fit" and type(fold) is int and fold in {0, 1, 2})
             or (row["role"] == "cal" and fold is None), "PUBLIC_CV_FOLD")
        group = (row["dataset"], row["question_group_id"])
        group_retrievers[group].add(row["retriever"])
        group_roles[group].add(row["role"])
        group_folds[group].add(fold)
        outcomes[key] = {name: row[name] for name in
                         ("a0_em", "a1_em", "a0_f1", "a1_f1")}
        parts[row["role"]].add(key)
        fold_by_key[key] = fold
        need(type(row["eligible"]) is bool and type(row["pair_eligible"]) is bool,
             "PUBLIC_ELIGIBILITY")
        for method in METHODS:
            numeric = row[method + "_features"]
            need(type(numeric) is list and len(numeric) == WIDTHS[method],
                 "PUBLIC_FEATURE_WIDTH")
            features[method][key] = {
                "eligible": row["eligible"], "numeric": numeric,
            }
    need(len(parts["fit"]) == expected_fit and len(parts["cal"]) == expected_cal,
         "PUBLIC_ROLE_COUNTS")
    need(len(group_retrievers) == expected_groups
         and all(values == set(RETRIEVERS) for values in group_retrievers.values())
         and all(len(values) == 1 for values in group_roles.values())
         and all(len(values) == 1 for values in group_folds.values()),
         "PUBLIC_GROUP_CONTRACT")
    return features, outcomes, parts, fold_by_key


def explicit_folds(fit_keys: set[tuple[str, str, str]],
                   fold_by_key: Mapping[tuple[str, str, str], int | None], *,
                   expected_validation: int = 3_600,
                   expected_training: int = 7_200) -> tuple[dict, ...]:
    folds = []
    for fold_index in range(3):
        validation = {key for key in fit_keys if fold_by_key[key] == fold_index}
        training = fit_keys - validation
        need(len(validation) == expected_validation
             and len(training) == expected_training, "EXPLICIT_FOLD_COUNTS")
        folds.append({
            "fold_index": fold_index,
            "train": training,
            "validation": validation,
        })
    need(set.union(*(fold["validation"] for fold in folds)) == fit_keys
         and not any(folds[i]["validation"] & folds[j]["validation"]
                     for i in range(3) for j in range(i)), "EXPLICIT_FOLD_PARTITION")
    return tuple(folds)


def normalize_private_identity_hashes(value: object) -> object:
    if type(value) is dict:
        return {
            key: ("<PRIVATE_IDENTITY_BINDING>" if key in IDENTITY_HASH_FIELDS
                  else normalize_private_identity_hashes(child))
            for key, child in value.items()
        }
    if type(value) is list:
        return [normalize_private_identity_hashes(child) for child in value]
    return value


def run(bundle: Path, source_root: Path) -> dict:
    bundle = bundle.resolve(); source_root = source_root.resolve()
    verify_manifest(bundle)
    metadata = read_json(bundle / "RELEASE_METADATA.json")
    need(metadata.get("status") == "PASS_PUBLIC_MISTRAL_TEXT_FREE_REPRO_BUNDLE",
         "RELEASE_STATUS")
    rows = read_jsonl(bundle / "data/development_numeric_rows.jsonl")
    features, outcomes, parts, fold_by_key = assemble(rows)
    folds = explicit_folds(parts["fit"], fold_by_key)

    sys.path.insert(0, str(source_root))
    try:
        tuning = importlib.import_module("src.arbitration.reader_development_tuning")
        threadpoolctl = importlib.import_module("threadpoolctl")
    finally:
        sys.path.pop(0)
    need(tuning.VARIANT_WIDTHS == WIDTHS, "SOURCE_VARIANTS")
    original_development_folds = tuning.development_folds
    events = []

    def event(value: dict) -> None:
        events.append({"sequence": len(events), **value})

    replayed = {}
    try:
        tuning.development_folds = lambda fit_keys: (
            folds if set(fit_keys) == set(parts["fit"])
            else (_ for _ in ()).throw(ReplayError("FOLD_KEY_SCOPE"))
        )
        with threadpoolctl.threadpool_limits(limits=1):
            for method in METHODS:
                replayed[method] = tuning.tune_recovery_head(
                    features[method], outcomes, parts, method, event,
                )
    finally:
        tuning.development_folds = original_development_folds
    need(len(events) == 168, "REPLAY_FIT_EVENT_COUNT")

    published = read_json(bundle / "data/tuning_results.json")
    published_events = read_jsonl(bundle / "data/fit_events.jsonl")
    need(normalize_private_identity_hashes(replayed)
         == normalize_private_identity_hashes(published),
         "TUNING_RESULTS_NUMERIC_MISMATCH")
    need(normalize_private_identity_hashes(events)
         == normalize_private_identity_hashes(published_events),
         "FIT_EVENTS_NUMERIC_MISMATCH")
    selected = {method: replayed[method]["selected_candidate_id"] for method in METHODS}
    return {
        "status": "PASS_EXACT_PUBLIC_MISTRAL_DEVELOPMENT_TUNING_REPLAY",
        "development_rows": len(rows),
        "fit_rows": len(parts["fit"]),
        "cal_rows": len(parts["cal"]),
        "cv_folds": 3,
        "methods": list(METHODS),
        "fit_events": len(events),
        "selected_candidates": selected,
        "numeric_results_exact_after_private_identity_hash_exemption": True,
        "private_identity_hash_exemption_only": sorted(IDENTITY_HASH_FIELDS),
        "tuning_module_sha256": sha256(
            source_root / "src/arbitration/reader_development_tuning.py"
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
        print(json.dumps({"status": "FAIL_PUBLIC_MISTRAL_TUNING_REPLAY",
                          "error_type": type(exc).__name__,
                          "diagnostic": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
