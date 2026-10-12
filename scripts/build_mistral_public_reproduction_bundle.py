#!/usr/bin/env python3
"""Build and replay a text-free Mistral reproduction bundle from accepted artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
from typing import Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("HGB_GBV_R", "HGB_ONLY_R", "GBV_ONLY_R")
DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")
RETRIEVERS = ("bm25", "dense", "hybrid")
IDENTITY_HASH_FIELDS = {
    "fit_keys_sha256", "cal_keys_sha256", "train_keys_sha256",
    "validation_keys_sha256",
}
QUALIFICATION_CATEGORIES = {
    "PASS_SECOND_READER_POSITIVE_REPLICATION",
    "MIXED_SECOND_READER_EVIDENCE",
    "NO_POSITIVE_SECOND_READER_REPLICATION",
}
PRIVATE_ID_PATTERN = re.compile(r"(?<![0-9a-f])[0-9a-f]{24,32}(?![0-9a-f])")
DEV_ROWS = 13_500
DEV_GROUPS = 4_500
DEV_FIT = 10_800
DEV_CAL = 2_700
TEST_ROWS = 18_000
TEST_GROUPS = 6_000
BOOTSTRAP_DRAWS = 20_000


class ExportError(RuntimeError):
    pass


def need(condition: object, label: str) -> None:
    if not condition:
        raise ExportError(label)


def canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    path = path.resolve()
    need(path.is_file(), "FILE_MISSING:" + str(path))
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def public_file_record(path: Path, root: Path) -> dict:
    path = path.resolve(); root = root.resolve()
    need(path.is_relative_to(root), "PUBLIC_FILE_OUTSIDE_ROOT")
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def read_json(path: Path) -> dict:
    need(path.is_file(), "JSON_MISSING:" + str(path))
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    need(type(value) is dict, "JSON_OBJECT:" + str(path))
    return value


def read_jsonl(path: Path) -> list[dict]:
    need(path.is_file(), "JSONL_MISSING:" + str(path))
    rows = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            value = json.loads(line)
            need(type(value) is dict, f"JSONL_OBJECT:{path}:{line_number}")
            rows.append(value)
    return rows


def write_bytes_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def write_json_once(path: Path, value: object) -> None:
    write_bytes_once(path, json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
    ).encode("utf-8") + b"\n")


def write_jsonl_once(path: Path, rows: Iterable[Mapping]) -> None:
    write_bytes_once(path, b"".join(canonical(dict(row)) + b"\n" for row in rows))


def verify_manifest(root: Path) -> set[Path]:
    manifest_path = root / "SHA256_MANIFEST.json"
    manifest = read_json(manifest_path)
    need(manifest.get("status") == "PASS"
         and manifest.get("exact_recursive_coverage") is True,
         "PRIVATE_MANIFEST_STATUS")
    expected = set()
    for item in manifest.get("files", []):
        path = (root / item["path"]).resolve()
        need(path.is_relative_to(root.resolve()) and path.is_file(),
             "PRIVATE_MANIFEST_PATH")
        need(path.stat().st_size == item.get("size_bytes")
             and sha256(path) == item.get("sha256"),
             "PRIVATE_MANIFEST_MEMBER:" + str(path))
        expected.add(path)
    actual = {path.resolve() for path in root.rglob("*") if path.is_file()}
    need(actual == expected | {manifest_path.resolve()},
         "PRIVATE_MANIFEST_COVERAGE:" + str(root))
    return actual


def validate_stage(
    namespace: Path,
    validation_path: Path,
    producer_status: str,
    validation_status: str,
    bindings: Mapping[str, str],
) -> dict:
    verify_manifest(namespace)
    receipt_path = namespace / "STAGE_RECEIPT.json"
    receipt = read_json(receipt_path)
    validation = read_json(validation_path)
    need(receipt.get("status") == producer_status, "PRODUCER_STATUS:" + namespace.name)
    need(validation.get("status") == validation_status,
         "VALIDATION_STATUS:" + namespace.name)
    need(validation.get("producer_manifest_sha256")
         == sha256(namespace / "SHA256_MANIFEST.json"),
         "VALIDATION_MANIFEST_BINDING:" + namespace.name)
    need(validation.get("producer_receipt_sha256") == sha256(receipt_path),
         "VALIDATION_RECEIPT_BINDING:" + namespace.name)
    data = {}
    for validation_key, filename in bindings.items():
        path = namespace / filename
        digest = sha256(path)
        need(validation.get(validation_key) == digest,
             "VALIDATION_DATA_BINDING:" + namespace.name + ":" + filename)
        data[filename] = path
    return {
        "namespace": namespace,
        "validation_path": validation_path,
        "receipt": receipt,
        "validation": validation,
        "data": data,
        "manifest_sha256": sha256(namespace / "SHA256_MANIFEST.json"),
        "receipt_sha256": sha256(receipt_path),
        "validation_sha256": sha256(validation_path),
    }


def validate_gates(
    development_client_acceptance: Path,
    formal_completion: Path,
    client_audit: Path,
    interpretation_lock: Path,
) -> dict:
    acceptance_root = development_client_acceptance.resolve().parent
    acceptance_manifest = read_json(acceptance_root / "SHA256_MANIFEST.json")
    need(acceptance_manifest.get("status")
         == "PASS_CLIENT_MISTRAL_DEVELOPMENT_TUNING_ACCEPTANCE_MANIFEST"
         and acceptance_manifest.get("exact_recursive_coverage") is True,
         "DEVELOPMENT_CLIENT_MANIFEST_STATUS")
    declared = set()
    for item in acceptance_manifest.get("files", []):
        path = (acceptance_root / item["path"]).resolve()
        need(path.is_relative_to(acceptance_root)
             and path.is_file()
             and path.stat().st_size == item.get("size_bytes")
             and sha256(path) == item.get("sha256"),
             "DEVELOPMENT_CLIENT_MANIFEST_MEMBER")
        declared.add(path)
    actual = {path.resolve() for path in acceptance_root.rglob("*") if path.is_file()}
    need(actual == declared | {(acceptance_root / "SHA256_MANIFEST.json").resolve()},
         "DEVELOPMENT_CLIENT_MANIFEST_COVERAGE")
    development = read_json(development_client_acceptance)
    completion = read_json(formal_completion)
    audit = read_json(client_audit)
    interpretation = read_json(interpretation_lock)
    need(development.get("status")
         == "PASS_CLIENT_MISTRAL_DEVELOPMENT_TUNING_ACCEPTANCE",
         "DEVELOPMENT_CLIENT_GATE")
    need(completion.get("status")
         == "PASS_MISTRAL_FORMAL_TEST_EXECUTION_V5_PENDING_CLIENT_SCIENTIFIC_AUDIT"
         and completion.get("stages_independently_accepted") == 11
         and completion.get("completed_test_executions") == 1,
         "FORMAL_COMPLETION_GATE")
    need(audit.get("status")
         == "PASS_CLIENT_AUTHENTICATED_MISTRAL_SECOND_READER_EXPERIMENT"
         and audit.get("authenticated_second_reader_experiment") is True
         and audit.get("qualification_category") in QUALIFICATION_CATEGORIES,
         "CLIENT_POSTTEST_GATE")
    need(audit.get("bindings", {}).get("completion_sha256")
         == sha256(formal_completion), "CLIENT_COMPLETION_BINDING")
    need(interpretation.get("status")
         == "FROZEN_BEFORE_MISTRAL_FORMAL_TEST_RESULTS"
         and interpretation.get("test_results_available_at_freeze") is False,
         "INTERPRETATION_GATE")
    need(audit.get("bindings", {}).get("interpretation_lock_sha256")
         == sha256(interpretation_lock), "CLIENT_INTERPRETATION_BINDING")
    return {
        "development_client_acceptance_sha256": sha256(development_client_acceptance),
        "formal_completion_sha256": sha256(formal_completion),
        "client_audit_sha256": sha256(client_audit),
        "interpretation_lock_sha256": sha256(interpretation_lock),
        "qualification_category": audit["qualification_category"],
        "positive_replication_claim_allowed": audit["positive_replication_claim_allowed"],
        "reader": audit["reader"],
        "reader_revision": audit["reader_revision"],
        "deployment": audit["deployment"],
    }


def anonymized_groups(
    rows: Sequence[Mapping], *, expected_groups: int,
    expected_per_dataset: int,
    datasets: Sequence[str] = DATASETS,
) -> dict[tuple[str, str], str]:
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        dataset, retriever, sample_id = (
            row.get("dataset"), row.get("retriever"), row.get("sample_id")
        )
        need(dataset in datasets and retriever in RETRIEVERS
             and type(sample_id) is str and sample_id,
             "PRIVATE_IDENTITY_SCHEMA")
        groups[(dataset, sample_id)].add(retriever)
    need(len(groups) == expected_groups
         and all(value == set(RETRIEVERS) for value in groups.values()),
         "PRIVATE_GROUP_SIBLINGS")
    mapping = {}
    for dataset in datasets:
        identifiers = sorted(sample_id for ds, sample_id in groups if ds == dataset)
        need(len(identifiers) == expected_per_dataset,
             "PRIVATE_DATASET_GROUP_COUNT:" + dataset)
        for index, sample_id in enumerate(identifiers):
            mapping[(dataset, sample_id)] = f"{dataset}-q{index:04d}"
    return mapping


def sanitized_identity_hashes(value: object) -> object:
    if type(value) is dict:
        return {
            key: ("<PRIVATE_IDENTITY_BINDING>" if key in IDENTITY_HASH_FIELDS
                  else sanitized_identity_hashes(child))
            for key, child in value.items()
        }
    if type(value) is list:
        return [sanitized_identity_hashes(child) for child in value]
    return value


def finite_metric(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def public_reason_code(value: object) -> str:
    if value is None:
        return "NONE"
    need(type(value) is str and bool(value)
         and re.fullmatch(r"[A-Za-z0-9_.:+-]+", value) is not None,
         "UNSAFE_FORCED_KEEP_REASON")
    return value


def development_public_rows(
    prelabels: Sequence[Mapping], outcomes: Sequence[Mapping],
    fold_by_key: Mapping[tuple[str, str, str], int], *,
    expected_rows: int = DEV_ROWS, expected_groups: int = DEV_GROUPS,
    expected_per_dataset: int = 1_500,
    expected_fit: int = DEV_FIT, expected_cal: int = DEV_CAL,
    datasets: Sequence[str] = DATASETS,
) -> tuple[list[dict], set[str]]:
    need(len(prelabels) == len(outcomes) == expected_rows, "DEVELOPMENT_COUNTS")
    mapping = anonymized_groups(
        prelabels, expected_groups=expected_groups,
        expected_per_dataset=expected_per_dataset, datasets=datasets,
    )
    outcome_map = {
        (row["dataset"], row["retriever"], row["sample_id"]): row
        for row in outcomes
    }
    need(len(outcome_map) == expected_rows, "DEVELOPMENT_OUTCOME_UNIQUE")
    public, private_ids = [], set()
    role_counts = defaultdict(int)
    for position, row in enumerate(prelabels):
        key = (row["dataset"], row["retriever"], row["sample_id"])
        need(row.get("position") == position and row.get("role") in {"fit", "cal"},
             "DEVELOPMENT_PRELABEL_ORDER")
        outcome = outcome_map.get(key)
        need(outcome is not None, "DEVELOPMENT_OUTCOME_IDENTITY")
        role = row["role"]; role_counts[role] += 1
        fold = fold_by_key.get(key) if role == "fit" else None
        need((role == "fit" and type(fold) is int and fold in {0, 1, 2})
             or (role == "cal" and fold is None), "DEVELOPMENT_FOLD")
        vectors = row.get("feature_vectors")
        need(type(vectors) is dict and set(vectors) == set(METHODS),
             "DEVELOPMENT_FEATURE_METHODS")
        for name in ("a0_em", "a1_em"):
            need(outcome.get(name) in (0, 1), "DEVELOPMENT_BINARY_METRIC")
        for name in ("a0_f1", "a1_f1"):
            need(finite_metric(outcome.get(name)), "DEVELOPMENT_F1")
        public.append({
            "position": position,
            "dataset": row["dataset"],
            "retriever": row["retriever"],
            "question_group_id": mapping[(row["dataset"], row["sample_id"])],
            "role": role,
            "cv_fold": fold,
            "pair_eligible": row["pair_eligible"],
            "eligible": row["eligible"],
            "forced_keep_reason_code": public_reason_code(
                row["forced_keep_reason"]
            ),
            "hgb_score": row["hgb_score"],
            "gbv_F0": row["gbv_F0"],
            "gbv_F1": row["gbv_F1"],
            "gbv_margin": row["gbv_margin"],
            "HGB_GBV_R_features": vectors["HGB_GBV_R"],
            "HGB_ONLY_R_features": vectors["HGB_ONLY_R"],
            "GBV_ONLY_R_features": vectors["GBV_ONLY_R"],
            "a0_em": outcome["a0_em"],
            "a1_em": outcome["a1_em"],
            "a0_f1": outcome["a0_f1"],
            "a1_f1": outcome["a1_f1"],
        })
        private_ids.add(row["sample_id"])
    need(role_counts == {"fit": expected_fit, "cal": expected_cal},
         "DEVELOPMENT_ROLE_COUNTS")
    return public, private_ids


def formal_public_rows(
    prelabels: Sequence[Mapping], actions: Sequence[Mapping],
    outcomes: Sequence[Mapping], *, expected_rows: int = TEST_ROWS,
    expected_groups: int = TEST_GROUPS, expected_per_dataset: int = 2_000,
    datasets: Sequence[str] = DATASETS,
) -> tuple[list[dict], set[str]]:
    need(len(prelabels) == len(actions) == len(outcomes) == expected_rows,
         "FORMAL_COUNTS")
    mapping = anonymized_groups(
        prelabels, expected_groups=expected_groups,
        expected_per_dataset=expected_per_dataset, datasets=datasets,
    )
    public, private_ids = [], set()
    for position, (prelabel, action, outcome) in enumerate(
        zip(prelabels, actions, outcomes, strict=True)
    ):
        identity = (prelabel["dataset"], prelabel["retriever"], prelabel["sample_id"])
        need(prelabel.get("position") == position
             and all(action.get(name) == value for name, value in zip(
                 ("dataset", "retriever", "sample_id"), identity, strict=True))
             and all(outcome.get(name) == value for name, value in zip(
                 ("dataset", "retriever", "sample_id"), identity, strict=True)),
             "FORMAL_IDENTITY_BINDING")
        vectors = prelabel.get("feature_vectors")
        need(type(vectors) is dict and set(vectors) == set(METHODS),
             "FORMAL_FEATURE_METHODS")
        for name in ("a0_em", "a1_em"):
            need(outcome.get(name) in (0, 1), "FORMAL_BINARY_METRIC")
        for name in ("a0_f1", "a1_f1"):
            need(finite_metric(outcome.get(name)), "FORMAL_F1")
        need(action.get("eligible") is prelabel.get("eligible")
             and action.get("forced_keep_reason") == prelabel.get("forced_keep_reason"),
             "FORMAL_ACTION_PRELABEL_BINDING")
        public.append({
            "position": position,
            "dataset": identity[0],
            "retriever": identity[1],
            "question_group_id": mapping[(identity[0], identity[2])],
            "pair_eligible": prelabel["pair_eligible"],
            "eligible": prelabel["eligible"],
            "forced_keep_reason_code": public_reason_code(
                prelabel["forced_keep_reason"]
            ),
            "hgb_score": prelabel["hgb_score"],
            "gbv_F0": prelabel["gbv_F0"],
            "gbv_F1": prelabel["gbv_F1"],
            "gbv_margin": prelabel["gbv_margin"],
            "HGB_GBV_R_features": vectors["HGB_GBV_R"],
            "HGB_ONLY_R_features": vectors["HGB_ONLY_R"],
            "GBV_ONLY_R_features": vectors["GBV_ONLY_R"],
            "scores": action["scores"],
            "actions": action["actions"],
            "a0_em": outcome["a0_em"],
            "a1_em": outcome["a1_em"],
            "a0_f1": outcome["a0_f1"],
            "a1_f1": outcome["a1_f1"],
        })
        private_ids.add(identity[2])
    return public, private_ids


def sanitized_failure_ledger(index_path: Path) -> dict:
    index = read_json(index_path)
    need(index.get("status") == "PASS_COMPLETE_MISTRAL_FAILURE_INDEX"
         and type(index.get("files")) is list,
         "FAILURE_INDEX_STATUS")
    paths = set(); rows = []
    for position, record in enumerate(index["files"]):
        path = Path(record["path"]).resolve()
        need(path not in paths and path.is_file(), "FAILURE_INDEX_PATH")
        paths.add(path)
        need(path.stat().st_size == record.get("size_bytes")
             and sha256(path) == record.get("sha256"),
             "FAILURE_INDEX_BINDING")
        # A complete private failure inventory also contains non-JSON evidence
        # such as stderr logs and superseded controller sources.  Their bytes
        # are authenticated by the private index, but their contents must not
        # be copied into the public bundle.  JSON metadata is used only when it
        # is available as a top-level object; malformed JSON is itself valid
        # failure evidence and is therefore kept as an opaque hashed record.
        value = {}
        if path.suffix.lower() == ".json":
            try:
                candidate = json.loads(path.read_text(encoding="utf-8-sig"))
                if type(candidate) is dict:
                    value = candidate
            except (OSError, UnicodeError, json.JSONDecodeError):
                value = {}
        diagnostic = value.get("diagnostic")
        rows.append({
            "failure_id": f"failure-{position:04d}",
            "source_size_bytes": path.stat().st_size,
            "source_sha256": sha256(path),
            "source_format": path.suffix.lower().lstrip(".") or "none",
            "status": value.get("status"),
            "stage": value.get("stage"),
            "error_type": value.get("error_type"),
            "diagnostic_present": diagnostic is not None,
            "diagnostic_sha256": (
                hashlib.sha256(str(diagnostic).encode("utf-8")).hexdigest()
                if diagnostic is not None else None
            ),
            "diagnostic_redacted": diagnostic is not None,
            "traceback_present_and_redacted": "traceback" in value,
        })
    return {
        "status": "PASS_SANITIZED_COMPLETE_MISTRAL_FAILURE_LEDGER",
        "private_failure_index_sha256": sha256(index_path),
        "failure_count": len(rows),
        "path_values_published": 0,
        "diagnostic_values_published": 0,
        "failures": rows,
    }


def seal_public_bundle(root: Path) -> None:
    manifest_path = root / "SHA256_MANIFEST.json"
    if manifest_path.exists():
        manifest_path.unlink()
    files = [
        public_file_record(path, root)
        for path in sorted(root.rglob("*"), key=lambda value: value.as_posix())
        if path.is_file()
    ]
    write_json_once(manifest_path, {
        "status": "PASS",
        "files": files,
        "excludes_only": "SHA256_MANIFEST.json",
        "exact_recursive_coverage": True,
    })


def private_bindings(stages: Mapping[str, dict]) -> dict:
    return {
        name: {
            "manifest_sha256": value["manifest_sha256"],
            "receipt_sha256": value["receipt_sha256"],
            "validation_sha256": value["validation_sha256"],
            "source_commit": value["receipt"].get("source_commit"),
            "data_sha256": {
                filename: sha256(path) for filename, path in value["data"].items()
            },
        }
        for name, value in stages.items()
    }


def assert_no_private_id_values(values: Iterable[object], private_ids: set[str]) -> None:
    def walk(value: object):
        if type(value) is dict:
            for key, child in value.items():
                yield str(key); yield from walk(child)
        elif type(value) is list:
            for child in value:
                yield from walk(child)
        elif type(value) is str:
            yield value
    for value in values:
        need(not any(text in private_ids for text in walk(value)),
             "PRIVATE_IDENTIFIER_LEAK")


def assert_text_release_safe(paths: Iterable[Path]) -> None:
    for path in paths:
        text = path.read_text(encoding="utf-8")
        need('"sample_id"' not in text, "PUBLIC_SAMPLE_ID_FIELD:" + path.name)
        need(PRIVATE_ID_PATTERN.search(text) is None,
             "PUBLIC_BENCHMARK_LIKE_IDENTIFIER:" + path.name)


def build(args: argparse.Namespace) -> Path:
    development_root = args.development_root.resolve()
    test_root = args.test_root.resolve() if args.test_root else None
    output = args.output.resolve()
    need(not output.exists(), "OUTPUT_EXISTS")
    need(not args.failure_output.resolve().exists(), "FAILURE_OUTPUT_EXISTS")
    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
    ).strip()
    need(not subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True,
    ).strip(), "PUBLIC_SOURCE_NOT_COMMITTED")
    if getattr(args, 'standard_registry', None):
        from scripts.mistral_standard_public_admission import load
        gates, stages = load(args.standard_registry.resolve(), development_root,
                             args.development_client_acceptance.resolve())
    else:
        gates = validate_gates(
            args.development_client_acceptance.resolve(),
            args.formal_completion.resolve(),
            args.client_audit.resolve(),
            args.interpretation_lock.resolve(),
        )

        stages = {
            "development_prelabel": validate_stage(
                development_root / "prelabel",
                development_root / "prelabel_validation/VALIDATION.json",
                "PASS_MISTRAL_DEVELOPMENT_PRELABEL_PENDING_INDEPENDENT",
                "PASS_INDEPENDENT_MISTRAL_DEVELOPMENT_PRELABEL_FREEZE",
                {"prelabel_rows_sha256": "PRELABEL_ROWS.jsonl"},
            ),
            "development_outcomes": validate_stage(
                development_root / "development_outcomes",
                development_root / "development_outcomes_validation/VALIDATION.json",
                "PASS_MISTRAL_DEVELOPMENT_OUTCOMES_PENDING_INDEPENDENT",
                "PASS_INDEPENDENT_MISTRAL_DEVELOPMENT_OUTCOMES",
                {"development_outcomes_sha256": "DEVELOPMENT_OUTCOMES.jsonl"},
            ),
            "development_tuning": validate_stage(
                development_root / "tuning",
                development_root / "tuning_validation/VALIDATION.json",
                "PASS_MISTRAL_DEVELOPMENT_TUNING_PENDING_INDEPENDENT",
                "PASS_INDEPENDENT_MISTRAL_DEVELOPMENT_TUNING",
                {
                    "tuning_results_sha256": "TUNING_RESULTS.json",
                    "fit_events_sha256": "FIT_EVENTS.jsonl",
                },
            ),
            "test_prelabel": validate_stage(
                test_root / "prelabel",
                test_root / "prelabel_validation/VALIDATION.json",
                "PASS_MISTRAL_TEST_PRELABEL_PENDING_INDEPENDENT",
                "PASS_INDEPENDENT_MISTRAL_TEST_PRELABEL_FREEZE",
                {"prelabel_rows_sha256": "PRELABEL_ROWS.jsonl"},
            ),
            "test_action_seal": validate_stage(
                test_root / "action_seal",
                test_root / "action_seal_validation/VALIDATION.json",
                "PASS_MISTRAL_TEST_ACTION_SEAL_PENDING_INDEPENDENT",
                "PASS_INDEPENDENT_MISTRAL_TEST_ACTION_SEAL",
                {"action_rows_sha256": "ACTION_ROWS.jsonl"},
            ),
            "test_outcomes": validate_stage(
                test_root / "test_outcomes",
                test_root / "test_outcomes_validation/VALIDATION.json",
                "PASS_MISTRAL_TEST_OUTCOMES_PENDING_INDEPENDENT",
                "PASS_INDEPENDENT_MISTRAL_TEST_OUTCOMES",
                {"test_outcomes_sha256": "TEST_OUTCOMES.jsonl"},
            ),
            "test_analysis": validate_stage(
                test_root / "analysis",
                test_root / "analysis_validation/VALIDATION.json",
                "PASS_MISTRAL_TEST_ANALYSIS_PENDING_INDEPENDENT",
                "PASS_INDEPENDENT_MISTRAL_TEST_ANALYSIS",
                {
                    "point_estimates_sha256": "POINT_ESTIMATES.json",
                    "intervals_sha256": "INTERVALS.json",
                    "bootstrap_weights_sha256": "BOOTSTRAP_QUESTION_WEIGHTS.u16le",
                    "bootstrap_draws_sha256": "BOOTSTRAP_DRAWS.jsonl",
                },
            ),
        }
    development_acceptance = read_json(args.development_client_acceptance.resolve())
    need(
        development_acceptance.get("development_outcomes", {}).get("manifest_sha256")
        == stages["development_outcomes"]["manifest_sha256"]
        and development_acceptance["development_outcomes"].get("receipt_sha256")
        == stages["development_outcomes"]["receipt_sha256"]
        and development_acceptance["development_outcomes"].get("validation_sha256")
        == stages["development_outcomes"]["validation_sha256"]
        and development_acceptance["development_outcomes"].get("data_sha256")
        == sha256(stages["development_outcomes"]["data"]["DEVELOPMENT_OUTCOMES.jsonl"]),
        "DEVELOPMENT_OUTCOMES_CLIENT_BINDING",
    )
    need(
        development_acceptance.get("tuning", {}).get("manifest_sha256")
        == stages["development_tuning"]["manifest_sha256"]
        and development_acceptance["tuning"].get("receipt_sha256")
        == stages["development_tuning"]["receipt_sha256"]
        and development_acceptance["tuning"].get("validation_sha256")
        == stages["development_tuning"]["validation_sha256"]
        and development_acceptance["tuning"].get("results_sha256")
        == sha256(stages["development_tuning"]["data"]["TUNING_RESULTS.json"])
        and development_acceptance["tuning"].get("events_sha256")
        == sha256(stages["development_tuning"]["data"]["FIT_EVENTS.jsonl"]),
        "DEVELOPMENT_TUNING_CLIENT_BINDING",
    )
    if not getattr(args, 'standard_registry', None):
        client_audit = read_json(args.client_audit.resolve())
        need(
            client_audit.get("bindings", {}).get("analysis_validation_sha256")
            == stages["test_analysis"]["validation_sha256"]
            and client_audit["bindings"].get("intervals_sha256")
            == sha256(stages["test_analysis"]["namespace"] / "INTERVALS.json"),
            "POSTTEST_CLIENT_ANALYSIS_BINDING",
        )

    sys.path.insert(0, str(ROOT))
    try:
        from src.arbitration import reader_development_tuning as tuning
        from scripts import replay_mistral_public_actions as replay_actions
        from scripts import replay_mistral_public_analysis as replay_analysis
        from scripts import replay_mistral_public_tuning as replay_tuning
    finally:
        sys.path.pop(0)

    dev_prelabels = read_jsonl(stages["development_prelabel"]["data"]["PRELABEL_ROWS.jsonl"])
    dev_outcomes = read_jsonl(stages["development_outcomes"]["data"]["DEVELOPMENT_OUTCOMES.jsonl"])
    fit_keys = {
        (row["dataset"], row["retriever"], row["sample_id"])
        for row in dev_prelabels if row.get("role") == "fit"
    }
    folds = tuning.development_folds(fit_keys)
    fold_by_key = {
        key: fold["fold_index"]
        for fold in folds for key in fold["validation"]
    }
    dev_public, dev_private_ids = development_public_rows(
        dev_prelabels, dev_outcomes, fold_by_key,
    )
    test_prelabels = read_jsonl(stages["test_prelabel"]["data"]["PRELABEL_ROWS.jsonl"])
    test_actions = read_jsonl(stages["test_action_seal"]["data"]["ACTION_ROWS.jsonl"])
    test_outcomes = read_jsonl(stages["test_outcomes"]["data"]["TEST_OUTCOMES.jsonl"])
    test_public, test_private_ids = formal_public_rows(
        test_prelabels, test_actions, test_outcomes,
    )
    tuning_results = sanitized_identity_hashes(read_json(
        stages["development_tuning"]["data"]["TUNING_RESULTS.json"]
    ))
    fit_events = sanitized_identity_hashes(read_jsonl(
        stages["development_tuning"]["data"]["FIT_EVENTS.jsonl"]
    ))
    if getattr(args, 'standard_registry', None):
        from scripts.mistral_standard_public_admission import sanitized_failure_ledger as standard_ledger
        failure_ledger = standard_ledger(args.failure_index.resolve())
    else:
        failure_ledger = sanitized_failure_ledger(args.failure_index.resolve())
    all_private_ids = dev_private_ids | test_private_ids
    assert_no_private_id_values(
        [dev_public, test_public, tuning_results, fit_events, failure_ledger],
        all_private_ids,
    )

    staging = output.parent / f".{output.name}.staging.{os.getpid()}"
    need(not staging.exists(), "STAGING_EXISTS")
    staging.mkdir(parents=True, exist_ok=False)
    args._staging = staging
    write_jsonl_once(staging / "data/development_numeric_rows.jsonl", dev_public)
    write_json_once(staging / "data/tuning_results.json", tuning_results)
    write_jsonl_once(staging / "data/fit_events.jsonl", fit_events)
    write_jsonl_once(staging / "data/formal_test_numeric_rows.jsonl", test_public)
    analysis = stages["test_analysis"]["namespace"]
    for filename in (
        "POINT_ESTIMATES.json", "INTERVALS.json", "BOOTSTRAP_STORAGE.json",
        "BOOTSTRAP_DRAWS.jsonl", "BOOTSTRAP_QUESTION_WEIGHTS.u16le",
    ):
        source = analysis / filename
        need(source.is_file(), "ANALYSIS_RELEASE_FILE:" + filename)
        target = staging / "analysis" / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    write_json_once(staging / "audit/SANITIZED_FAILURE_LEDGER.json", failure_ledger)

    core_paths = (
        "src/arbitration/reader_development_tuning.py",
        "src/arbitration/reader_test_prediction.py",
        "scripts/mistral_test_analysis_math.py",
        "scripts/empirical_analysis_storage.py",
        "src/evaluation/batch_allocation.py",
    )
    metadata = {
        "schema_version": 1,
        "status": "PASS_PUBLIC_MISTRAL_TEXT_FREE_REPRO_BUNDLE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cas_q3_status_at_release": "NOT_READY",
        "reader": gates["reader"],
        "reader_revision": gates["reader_revision"],
        "deployment": gates["deployment"],
        "qualification_category": gates["qualification_category"],
        "positive_replication_claim_allowed": gates["positive_replication_claim_allowed"],
        "counts": {
            "development_rows": DEV_ROWS,
            "development_question_groups": DEV_GROUPS,
            "development_fit_rows": DEV_FIT,
            "development_calibration_rows": DEV_CAL,
            "formal_test_rows": TEST_ROWS,
            "formal_test_question_groups": TEST_GROUPS,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "sanitized_failures": failure_ledger["failure_count"],
        },
        "identity_policy": {
            "benchmark_text_included": False,
            "answer_text_included": False,
            "retrieved_passages_included": False,
            "private_sample_ids_included": False,
            "anonymous_ids_preserve_dataset_local_lexicographic_order": True,
            "private_identity_hash_values_replaced": True,
        },
        "gates": gates,
        "private_stage_bindings": private_bindings(stages),
        "private_failure_index_sha256": sha256(args.failure_index.resolve()),
        "public_replay_source": {
            "commit": git_head,
            "core_file_sha256": {
                relative: sha256(ROOT / relative) for relative in core_paths
            },
        },
        "claim_boundary": (
            "This bundle enables exact numerical replay. It does not independently "
            "authorize a positive replication, superiority, or Submission Ready claim."
        ),
    }
    assert_no_private_id_values([metadata], all_private_ids)
    write_json_once(staging / "RELEASE_METADATA.json", metadata)
    assert_text_release_safe((
        staging / "data/development_numeric_rows.jsonl",
        staging / "data/tuning_results.json",
        staging / "data/fit_events.jsonl",
        staging / "data/formal_test_numeric_rows.jsonl",
        staging / "audit/SANITIZED_FAILURE_LEDGER.json",
        staging / "RELEASE_METADATA.json",
    ))
    seal_public_bundle(staging)

    replay_reports = [
        replay_tuning.run(staging, ROOT),
        replay_actions.run(staging, ROOT),
        replay_analysis.run(staging, ROOT),
    ]
    need([report["status"] for report in replay_reports] == [
        "PASS_EXACT_PUBLIC_MISTRAL_DEVELOPMENT_TUNING_REPLAY",
        "PASS_EXACT_PUBLIC_MISTRAL_SCORE_AND_ACTION_REPLAY",
        "PASS_EXACT_PUBLIC_MISTRAL_ANALYSIS_REPLAY",
    ], "PUBLIC_REPLAY_SEQUENCE")
    write_json_once(staging / "REPLAY_ACCEPTANCE.json", {
        "status": "PASS_COMPLETE_PUBLIC_MISTRAL_NUMERIC_REPLAY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reports": replay_reports,
    })
    seal_public_bundle(staging)
    replay_tuning.verify_manifest(staging)
    os.replace(staging, output)
    return output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root", required=True, type=Path)
    parser.add_argument("--development-client-acceptance", required=True, type=Path)
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--standard-registry", type=Path)
    parser.add_argument("--formal-completion", type=Path)
    parser.add_argument("--client-audit", type=Path)
    parser.add_argument("--interpretation-lock", type=Path)
    parser.add_argument("--failure-index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--failure-output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        output = build(args)
    except Exception as exc:
        failure_output = args.failure_output.resolve()
        failure = {
            "schema_version": 1,
            "status": "FAIL_MISTRAL_PUBLIC_REPRODUCTION_BUNDLE_BUILD",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "cas_q3_status": "NOT_READY",
            "error_type": type(exc).__name__,
            "diagnostic": str(exc),
            "traceback": traceback.format_exc(),
            "output_created": args.output.resolve().exists(),
            "staging_preserved": str(getattr(args, "_staging", "")),
        }
        if not failure_output.exists():
            write_json_once(failure_output, failure)
        print(json.dumps({
            "status": failure["status"],
            "error_type": failure["error_type"],
            "diagnostic": failure["diagnostic"],
            "failure_output": str(failure_output),
        }, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "PASS_PUBLIC_MISTRAL_TEXT_FREE_REPRO_BUNDLE_AND_REPLAY",
        "output": str(output),
        "manifest_sha256": sha256(output / "SHA256_MANIFEST.json"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
