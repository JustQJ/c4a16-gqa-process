"""Summarize JUnit and per-case JSON into stable CSV and JSON outputs."""

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from .golden_cache import save_json


def report(root, junit):
    records = [json.loads(p.read_text()) for p in sorted((root / "records").glob("*/*.json"))]
    counts = Counter()
    if junit.exists():
        tests = list(ET.parse(junit).iter("testcase"))
        for test in tests:
            status = next((tag for tag in ("failure", "error", "skipped") if test.find(tag) is not None), "passed")
            counts[status] += 1
    result = dict(junit=dict(counts), records=dict(Counter(item["status"] for item in records)),
                  suites=dict(Counter(item["case"]["suite"] for item in records)))
    for field in ("attention", "lse"):
        values = [item["metrics"][field]["max_abs"] for item in records if field in item.get("metrics", {})]
        if values:
            result[f"{field}_max_abs"] = max(values)
    fractions = [metrics["pass_fraction"] for item in records
                 if "pass_fraction" in (metrics := item.get("metrics", {}).get("attention", {}))]
    if fractions:
        result["attention_min_pass_fraction"] = min(fractions)
    save_json(root / "summary.json", result)
    columns = ("case", "suite", "kind", "tp", "heads", "kv_heads", "page", "status", "mode", "inputs", "input_id",
               "attention_max_abs", "attention_pass_fraction", "attention_mismatched",
               "attention_max_normalized_mismatch", "lse_max_abs", "q_tile", "kv_tile", "sections", "flashdecode",
               "metric", "time_us", "min_us", "max_us", "spread_pct")
    if any("fia_v5_provenance" in item for item in records):
        columns += ("fia_v5_time_us", "fia_v5_over_flashinfer")
    with (root / "cases.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for item in records:
            case = item["case"]
            metadata = item.get("metadata", {})
            row = {field: case[field] for field in ("suite", "kind", "tp", "heads", "kv_heads", "page")}
            row.update(case=case["name"], status=item["status"], inputs=item["profile"], mode=item["mode"],
                       input_id=item["input_id"])
            row.update({field: item.get(field) for field in ("metric", "time_us", "min_us", "max_us", "spread_pct")})
            if "fia_v5_time_us" in columns:
                row.update(fia_v5_time_us=item.get("fia_v5_timing", {}).get("time_us"),
                           fia_v5_over_flashinfer=item.get("fia_v5_over_flashinfer"))
            for field in ("attention", "lse"):
                row[f"{field}_max_abs"] = item.get("metrics", {}).get(field, {}).get("max_abs")
            attn = item.get("metrics", {}).get("attention", {})
            row.update({f"attention_{field}": attn.get(field) for field in
                        ("pass_fraction", "mismatched", "max_normalized_mismatch")})
            row.update({field: metadata.get(field) for field in ("q_tile", "kv_tile", "sections", "flashdecode")})
            writer.writerow(row)
    print(json.dumps(result, sort_keys=True))



MATCHED_FIELDS = ("case", "input_id", "profile", "metric", "warmup", "rounds", "repeats")
MATCHED_ENV = ("backend", "device_id", "visible_devices", "device_name", "torch", "torch_npu", "cann_home")


def load_records(run):
    records = {}
    for path in sorted((run / "records").glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["phase"] != "performance" or record["status"] != "passed":
            raise ValueError(f"Comparison requires successful performance records: {path}")
        records[record["case"]["name"]] = record
    if not records:
        raise ValueError(f"No performance records under {run}")
    provenance = next(iter(records.values()))["provenance"]
    if any(record["provenance"] != provenance for record in records.values()):
        raise ValueError(f"Mixed device environments or builds under {run}")
    return records


def compare(baseline, candidate, output):
    left, right = load_records(baseline), load_records(candidate)
    if left.keys() != right.keys():
        raise ValueError(f"Different case sets: {sorted(left.keys() ^ right.keys())}")
    rows = []
    for case, a in left.items():
        b = right[case]
        if (any(a[key] != b[key] for key in MATCHED_FIELDS)
                or any(a["provenance"][key] != b["provenance"][key] for key in MATCHED_ENV)):
            raise ValueError(f"Different inputs, device, runtime or timing settings for {case}")
        rows.append(dict(case=case, suite=a["case"]["suite"], kind=a["case"]["kind"], metric=a["metric"],
                         baseline_mode=a["mode"], candidate_mode=b["mode"], baseline_us=a["time_us"],
                         candidate_us=b["time_us"], baseline_over_candidate=a["time_us"] / b["time_us"]))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(output / "summary.json", dict(
        cases=len(rows), baseline=str(baseline.resolve()), candidate=str(candidate.resolve()),
        baseline_provenance=next(iter(left.values()))["provenance"],
        candidate_provenance=next(iter(right.values()))["provenance"],
    ))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    if len(args.paths) == 1:
        root = args.paths[0]
        report(root, root / "junit.xml")
    elif len(args.paths) == 3:
        compare(*args.paths)
    else:
        parser.error("Specify a result directory or baseline, candidate and output directories")


if __name__ == "__main__":
    main()
