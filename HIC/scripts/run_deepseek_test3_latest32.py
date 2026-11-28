"""Freeze and run the latest-32 retrospective A/B replay over DeepSeek Test 3."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from run_deepseek_hic_case import (
    ROOT, _canonical_hash, _parse_iso_date, _preflight, _safe_run_id,
    _validate_collection, _write_json, load_case_input, predict,
)
from LLM.native_hic_data import (
    _dataset_spec, _make_window, _read_grouped_rows_without_targets,
    _target_blind_history_row,
)
from LLM.qdrant_store import CORRECTION_SUPPLEMENT_FIELD, QdrantHicStore, _retrieval_correction


COLLECTION = "DeepSeek Test 3"
COUNT = 686
CLASSIFICATION = "retrospective_latest32_all_test3_points"
CASE_RUNS = ROOT / "LLM/evaluations/DeepSeek HIC New Cases"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_input(held, data_dir):
    query = held["query"]
    spec = _dataset_spec(query["dataset"])
    start = _parse_iso_date(query["history_start"], "history_start")
    cutoff = _parse_iso_date(query["forecast_cutoff"], "forecast_cutoff")
    group = tuple(query["entity"].split("|")) if spec.group_columns else ()
    groups, _, fields = _read_grouped_rows_without_targets(
        data_dir / spec.filename, spec, max_period_end=cutoff,
    )
    history = [_target_blind_history_row(stamp, row) for stamp, row in groups[group]
               if start <= stamp <= cutoff]
    if len(history) != spec.sequence_length or any(row is None for row in history):
        raise ValueError(f"Invalid pre-cutoff history for {query['case_id']}")
    # Target timestamps and last period end are part of the frozen manifest.
    # Only the pre-cutoff rows supply numeric values or facts.
    target = [(datetime.fromisoformat(stamp), {}) for stamp in query["target_timestamps"]]
    target[-1][1]["end_date"] = query["target_end"]
    horizon = query["horizon"]
    case, _, _ = _make_window(
        history + target, 0, dataset=query["dataset"], spec=spec, fieldnames=fields,
        group_key=group, split=held["old_split"], horizon=horizon,
        include_empty_news=True, include_target_truth=False,
    )
    if (case["case_id"] != query["case_id"] or case["history_start"] != query["history_start"]
            or case["history_end"] != query["forecast_cutoff"]
            or case["target_start"] != query["target_start"] or case["target_end"] != query["target_end"]):
        raise ValueError(f"Reconstructed dates or identity differ for {query['case_id']}")
    case["target_timestamps"] = query["target_timestamps"]
    return {
        "case": case,
        "contract": {key: query[key] or "unknown" for key in ("horizon", "target", "unit", "frequency")},
        "dataset_description": f"Historical {query['dataset']} time series from the frozen replay.",
    }


def prepare(args, directory):
    manifest = read_json(args.manifest)
    held = manifest["holdouts"]
    ids = {row["heldout_point_id"] for row in held}
    configurations = {(row["query"]["dataset"], row["query"]["horizon"]) for row in held}
    if len(held) != 32 or len(ids) != 32 or len(configurations) != 32:
        raise ValueError("Expected exactly 32 distinct held-out points and configurations")
    # Construct all inputs before creating the frozen batch.
    inputs = [make_input(row, args.data_dir) for row in held]
    directory.mkdir(parents=True, exist_ok=False)
    jobs = []
    for index, (row, content) in enumerate(zip(held, inputs, strict=True), 1):
        path = directory / f"{index:02d}.json"
        _write_json(path, content, create_only=True)
        loaded = load_case_input(path)
        jobs.append({
            "file": path.name, "input_sha256": loaded["input_sha256"],
            "run_id": _safe_run_id(f"{args.batch_id}-{index:02d}"),
            "heldout_point_id": row["heldout_point_id"], "case_id": loaded["case"]["case_id"],
            "dataset": loaded["case"]["dataset"], "horizon": loaded["contract"]["horizon"],
        })
    batch = {
        "classification": CLASSIFICATION, "holdout_manifest_sha256": file_sha(args.manifest),
        "collection": COLLECTION, "point_count": COUNT, "collection_sha256": args.collection_sha256,
        "retrieval_mode": "exact_cosine_top1_all_686", "jobs": jobs,
        "holdout_truth_read": False, "outer_test_read": False,
    }
    _write_json(directory / "batch.json", batch, create_only=True)
    print(json.dumps({"prepared": len(jobs), "batch": str(directory / "batch.json")}), flush=True)


def check_library(batch, url):
    store = QdrantHicStore(model_id="BAAI/bge-m3", collection_name=COLLECTION, url=url)
    try:
        _validate_collection(store, expected_points=COUNT)
        external = {job["heldout_point_id"] for job in batch["jobs"]}
        rows, offset = [], None
        while True:
            page, offset = store.client.scroll(COLLECTION, limit=128, offset=offset,
                                               with_payload=True, with_vectors=True)
            for point in page:
                point_id = str(point.id)
                if (point_id in external or CORRECTION_SUPPLEMENT_FIELD not in point.payload
                        or not _retrieval_correction(point.payload)):
                    raise ValueError(f"Unexpected point or missing note addendum: {point_id}")
                rows.append({"id": point_id, "payload": point.payload, "vector": point.vector})
            if offset is None:
                break
        sha = _canonical_hash(sorted(rows, key=lambda row: row["id"]))
        if len(rows) != COUNT or sha != batch["collection_sha256"]:
            raise ValueError("Test 3 content does not match the frozen batch")
    finally:
        store.client.close()


def run(args, directory):
    batch_path = directory / "batch.json"
    batch = read_json(batch_path)
    jobs = batch["jobs"]
    if batch["classification"] != CLASSIFICATION or len(jobs) != 32:
        raise ValueError("Unexpected replay batch")
    for job in jobs:
        loaded = load_case_input(directory / job["file"])
        if loaded["input_sha256"] != job["input_sha256"]:
            raise ValueError(f"Frozen input changed for {job['run_id']}")
    check_library(batch, args.qdrant_url)
    preflight = _preflight(collection=COLLECTION, url=args.qdrant_url, expected_points=COUNT)
    print(json.dumps({"checked_cases": len(jobs), "reviewed_points": COUNT,
                      "provider_key_configured": preflight["ready"]}), flush=True)
    if args.command == "check":
        return
    if not preflight["ready"]:
        raise RuntimeError("Configure DEEPSEEK_API_KEY before replay")

    report = {"batch_sha256": file_sha(batch_path), "classification": CLASSIFICATION,
              "collection_sha256": batch["collection_sha256"], "predictions": [],
              "holdout_truth_read": False, "outer_test_read": False}
    report_path = directory / "prediction_progress.json"
    if report_path.exists():
        existing = read_json(report_path)
        if existing["batch_sha256"] != report["batch_sha256"]:
            raise ValueError("Frozen batch changed since the run began")
    attempted = 0
    for job in jobs:
        run_dir = CASE_RUNS / job["run_id"]
        try:
            result = predict(SimpleNamespace(
                input=directory / job["file"], run_id=job["run_id"], resume=run_dir.exists(),
                collection=COLLECTION, expected_points=COUNT, qdrant_url=args.qdrant_url,
                replay_library_sha256=batch["collection_sha256"],
            ))
        except Exception as error:
            failure = {"run_id": job["run_id"], "type": type(error).__name__, "message": str(error)[:240]}
            _write_json(directory / "last_failure.json", failure)
            print(json.dumps(failure), flush=True)
            raise
        selected = result["retrieval_trace"]["selected"][0]
        report["predictions"].append({**job, "result_sha256": file_sha(run_dir / "result.json"),
                                      "top1_point": selected["point_id"], "cosine": selected["similarity"],
                                      "correction_sha256": hashlib.sha256(selected["correction"].encode()).hexdigest()})
        _write_json(report_path, report)
        attempted += 1
        print(json.dumps({"completed": attempted, "total": len(jobs), "case": job["run_id"]}), flush=True)
    check_library(batch, args.qdrant_url)
    lock_path = directory / "forecast_lock.json"
    if lock_path.exists():
        if read_json(lock_path) != report:
            raise RuntimeError("Completed forecasts differ from the existing lock")
    else:
        _write_json(lock_path, report, create_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="freeze pre-cutoff case inputs")
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--data-dir", type=Path, default=ROOT / "data")
    prep.add_argument("--collection-sha256", required=True)
    prep.add_argument("--batch-id", required=True)
    for command in ("check", "predict"):
        sub = commands.add_parser(command)
        sub.add_argument("--batch-id", required=True)
        sub.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    args = parser.parse_args()
    if len(args.batch_id) > 77:
        parser.error("batch ID is too long for per-case run IDs")
    directory = ROOT / "local_cases" / _safe_run_id(args.batch_id)
    if args.command == "prepare":
        prepare(args, directory)
    else:
        run(args, directory)


if __name__ == "__main__":
    main()
