import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("reproduction/acceptance.json"))
parser.add_argument("--data-root", type=Path, default=Path("data/llm-srbench"))
parser.add_argument("--credential-file", type=Path, default=Path.home() / ".config/symbolicarena/cpa-core50.json")
parser.add_argument("--output-root", type=Path, required=True)
parser.add_argument("--case", default="all", choices=["all", "synth", "transform", "transform_anon"])
args = parser.parse_args()
config = json.loads(args.config.read_text())
credential = json.loads(args.credential_file.read_text())
assert credential["base_url"].rstrip("/") == config["endpoint"].rstrip("/")
assert not args.output_root.exists(), "Choose a new output directory to preserve previous evidence"
args.output_root.mkdir(parents=True)
environment = os.environ.copy()
environment.update({
    "DEEPSEEK_API_KEY": credential["api_key"],
    "DEEPSEEK_ENDPOINT": config["endpoint"],
    "DEEPSEEK_REQUEST_TIMEOUT_SECONDS": str(config["request_timeout_seconds"]),
    "DEEPSEEK_EXTRA_BODY": json.dumps({"thinking": config["thinking"], "reasoning_effort": config["reasoning_effort"]}),
    "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "JULIA_NUM_THREADS": "2",
})
source_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
manifest = {
    "source_revision": source_revision,
    "config": config,
    "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
    "dataset_manifest_sha256": hashlib.sha256(Path("reproduction/dataset-manifest.json").read_bytes()).hexdigest(),
    "python": sys.executable,
}
(args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def run_case(case):
    output = args.output_root / case["id"]
    output.mkdir()
    command = [
        str(Path(sys.executable).with_name("sr-harness")), "benchmark",
        "--algorithm", "sr_harness", "--datasets", case["dataset"],
        "--problem_names", case["problem"], "--data_root", str(args.data_root.resolve()),
        "--save_path", str(output.resolve()), "--seed", str(config["seed"]),
        "--llm_provider", config["provider"], "--llm_model", config["model"],
        "--llm_max_tokens", str(config["max_tokens"]),
        "--validation_fraction", str(config["validation_fraction"]),
        "--split_random_state", str(config["split_random_state"]),
        "-R", str(config["R"]), "-C", str(config["C"]),
        "-L", str(config["L"]), "-K", str(config["K"]),
        "--tools", *config["tools"], "--debug",
    ]
    if case["anonymize"]:
        command.append("--anonymize")
    started_at = time.time()
    started = time.monotonic()
    with (output / "native.log").open("w") as log:
        completed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    status = {"case": case["id"], "returncode": completed.returncode, "seconds": time.monotonic() - started,
              "started_at": started_at, "finished_at": time.time()}
    (output / "execution.json").write_text(json.dumps(status, indent=2) + "\n")
    assert completed.returncode == 0, status
    result_path = output / "results" / f"{case['dataset']}_{case['problem']}.jsonl"
    result = json.loads(result_path.read_text())
    assert "error" not in result and result["discovered_expression"], result_path
    for metric in ("mse", "nmse", "r2", "acc01"):
        assert math.isfinite(result["id_metrics"][metric]), metric
    if case["id"] == "synth":
        assert result["ood_metrics"] is not None
        assert math.isfinite(result["ood_metrics"]["nmse"])
    assert isinstance(result["symbolic_acc"], bool), result["symbolic_acc_detail"]
    status.update({
        "problem": case["problem"], "anonymize": case["anonymize"],
        "expression": result["discovered_expression"], "id_metrics": result["id_metrics"],
        "ood_metrics": result["ood_metrics"], "symbolic_acc": result["symbolic_acc"],
        "symbolic_acc_detail": result["symbolic_acc_detail"],
        "result_path": str(result_path), "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
    })
    (output / "verification.json").write_text(json.dumps(status, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({key: status[key] for key in ("case", "returncode", "seconds", "symbolic_acc")}), flush=True)
    return status


cases = [case for case in config["cases"] if args.case in {"all", case["id"]}]
with ThreadPoolExecutor(max_workers=len(cases)) as pool:
    results = list(pool.map(run_case, cases))
report = {"config": str(args.config), "runs": results, "formal_paper_reproduction": False}
(args.output_root / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
