import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import sr_harness_engine as engine

from sr_harness.cli.benchmark import anonymize_problem, compute_metrics, load_problems
from sr_harness.core.search import CandidateRecord, SearchRunState, json_value
from sr_harness.utils import setup_logging


parser = argparse.ArgumentParser()
parser.add_argument("output_root", type=Path)
parser.add_argument("--data-root", type=Path, default=Path("data/llm-srbench"))
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
assert not args.output.exists() or not any(args.output.iterdir()), "Choose a new evidence directory"
args.output.mkdir(parents=True, exist_ok=True)
setup_logging(info_level="warning")
manifest = json.loads((args.output_root / "manifest.json").read_text())
config = manifest["config"]
unresolved = []
reports = []


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(formula, samples, symbols):
    prediction = np.asarray(engine.parse(formula).eval({
        symbol: samples[:, index] for index, symbol in enumerate(symbols) if index > 0
    }), dtype=float)
    prediction = np.broadcast_to(prediction.reshape(-1), (len(samples),))
    metrics = compute_metrics(prediction, samples[:, 0])
    return {"metrics": json_value(metrics), "quality_metric": "LLM-SRBench Acc@0.1",
            "quality_score": json_value(metrics.get("acc01")), "all_finite": bool(np.isfinite(prediction).all())}


for case in config["cases"]:
    case_root = args.output_root / case["id"]
    verification = json.loads((case_root / "verification.json").read_text())
    experiments = list((case_root / "experiments").iterdir())
    assert len(experiments) == 1
    experiment = experiments[0]
    run_metadata = json.loads((experiment / "run.json").read_text())
    started = datetime.fromisoformat(run_metadata["created_at"]).timestamp()
    nodes_path = experiment / "nodes.jsonl"
    nodes = [json.loads(line) for line in nodes_path.read_text().splitlines()]
    assert nodes and all("tool_results" in node["detail"] for node in nodes)
    nodes.sort(key=lambda node: node["created_at"])
    finished = verification.get("search_finished_at") or datetime.fromisoformat(nodes[-1]["created_at"]).timestamp()
    problem = next(item for item in load_problems(case["dataset"], str(args.data_root))
                   if item.equation_idx == case["problem"])
    if case["anonymize"]:
        problem = anonymize_problem(problem)
    state = SearchRunState(save_path=None, ranking_metric="mse", larger_is_better=False)
    position = 0
    previous_formula = None
    previous_source = None
    previous_minute = None
    rows = []
    points = [(minute, started + 60 * minute, False)
              for minute in range(1, math.floor((finished - started) / 60) + 1)]
    points.append((math.ceil((finished - started) / 60), finished, True))
    for minute, cutoff, terminal in points:
        while position < len(nodes) and datetime.fromisoformat(nodes[position]["created_at"]).timestamp() <= cutoff:
            node = nodes[position]
            for result in node["detail"]["tool_results"]:
                detail = result["result"]
                if result["ok"] and detail.get("is_candidate"):
                    state.push_candidate(CandidateRecord(detail["formula"], node["node_id"], detail))
            position += 1
        candidates = state.ranked_candidates()
        candidate = candidates[0] if candidates else None
        formula = candidate.formula if candidate else None
        key = f"clean/sr_harness/{case['id']}:{case['problem']}/seed{config['seed']}/minute{minute}"
        row = {
            "logical_key": key, "condition": "clean", "algorithm": "sr_harness",
            "dataset_id": f"{case['id']}:{case['problem']}", "seed": config["seed"], "minute": minute,
            "elapsed_seconds": cutoff - started, "terminal": terminal, "expression": formula,
            "candidate_node_id": candidate.node_id if candidate else None,
            "carry_forward": {"source_minute": previous_minute, "source_node_id": previous_source}
                if formula and formula == previous_formula else None,
            "source_path": str(nodes_path), "source_sha256": sha256(nodes_path),
            "source_revision": manifest["source_revision"],
            "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
            "evaluation_profile": "upstream LLM-SRBench numerical metrics; validation MSE candidate selection",
            "judge_model": config["model"], "judge_version": "unresolved_per_minute_six_axis_judges",
            "ID": evaluate(formula, problem.test_samples, problem.symbols) if formula else None,
            "OOD": evaluate(formula, problem.ood_test_samples, problem.symbols)
                if formula and problem.ood_test_samples is not None else None,
            "SYM": {"score": None, "status": "unresolved", "ground_truth": problem.gt_expression.to_str()},
            "MIN": {"score": None, "status": "unresolved", "native_complexity": candidate.complexity if candidate else None},
            "EFF": {"score": None, "cumulative": None,
                    "relative_search_progress": max((node["coord"]["L"] for node in nodes[:position]), default=0) / config["L"]},
            "STAB": {"score": None, "status": "unresolved_single_seed",
                     "valid_candidate": candidate is not None},
        }
        reasons = ["minute SYM/MIN semantic judgments not collected", "EFF scoring profile not configured", "single seed cannot establish STAB"]
        if formula is None:
            reasons.append("no candidate available at this timestamp")
        if problem.ood_test_samples is None:
            reasons.append("official Transform input has no OOD split")
        unresolved.append({"logical_key": key, "reasons": reasons})
        rows.append(row)
        previous_formula = formula
        previous_source = candidate.node_id if candidate else None
        previous_minute = minute
    assert rows[-1]["expression"] == verification["expression"]
    for split, key in (("ID", "id_metrics"), ("OOD", "ood_metrics")):
        if verification[key] is not None:
            for metric in ("mse", "nmse", "r2", "acc01"):
                recovered = rows[-1][split]["metrics"][metric]
                original = verification[key][metric]
                assert (recovered is None and original is None) or np.isclose(recovered, original, rtol=1e-12, atol=1e-12)
    responses = [json.loads(line) for line in (experiment / "response.jsonl").read_text().splitlines()]
    usage = {}
    for response in responses:
        for name, value in response["usage"]["token"].items():
            usage[name] = usage.get(name, 0) + value
    (args.output / f"{case['id']}-minutes.jsonl").write_text("".join(
        json.dumps(json_value(row), ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    ))
    reports.append({
        **verification, "source_revision": manifest["source_revision"],
        "search_responses": len(responses), "search_token_usage": usage,
        "judge_token_usage": verification.get("judge_token_usage"),
        "judge_token_status": "recorded" if verification.get("judge_token_usage") is not None else "not recorded",
        "minute_records": len(rows), "native_candidate_selection_replayed": True,
        "final_metrics_replayed": True,
        "native_evidence": [{"path": str(path), "sha256": sha256(path)}
                            for path in sorted(case_root.rglob("*")) if path.is_file()],
    })
(args.output / "unresolved.json").write_text(json.dumps(unresolved, indent=2, ensure_ascii=False) + "\n")
report = {"runs": reports, "formal_paper_reproduction": False, "formal_six_axis_ready": False,
          "dataset_manifest_sha256": manifest["dataset_manifest_sha256"], "config": config}
(args.output / "verification.json").write_text(json.dumps(json_value(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps({"runs": len(reports), "minute_records": sum(item["minute_records"] for item in reports),
                  "final_metrics_replayed": True, "formal_six_axis_ready": False}))
