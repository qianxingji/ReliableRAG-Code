#!/usr/bin/env python3
"""Run all three public Mistral numeric replay stages in dependency order."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import replay_mistral_public_actions as actions
from scripts import replay_mistral_public_analysis as analysis
from scripts import replay_mistral_public_tuning as tuning


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, type=Path)
    args = parser.parse_args()
    reports = [
        tuning.run(args.bundle, ROOT),
        actions.run(args.bundle, ROOT),
        analysis.run(args.bundle, ROOT),
    ]
    statuses = [report["status"] for report in reports]
    expected = [
        "PASS_EXACT_PUBLIC_MISTRAL_DEVELOPMENT_TUNING_REPLAY",
        "PASS_EXACT_PUBLIC_MISTRAL_SCORE_AND_ACTION_REPLAY",
        "PASS_EXACT_PUBLIC_MISTRAL_ANALYSIS_REPLAY",
    ]
    if statuses != expected:
        raise RuntimeError("MISTRAL_PUBLIC_REPLAY_STATUS_SEQUENCE")
    print(json.dumps({
        "status": "PASS_COMPLETE_PUBLIC_MISTRAL_NUMERIC_REPLAY",
        "stage_statuses": statuses,
        "bundle": str(args.bundle.resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
