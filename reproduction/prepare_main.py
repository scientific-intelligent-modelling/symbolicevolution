import argparse
import hashlib
import json
from pathlib import Path

import requests

from sr_harness.cli.benchmark import DATASET_SPLITS, load_problems
from sr_harness.utils import setup_logging


parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--credential-file", type=Path, default=Path.home() / ".config/symbolicarena/cpa-core50.json")
args = parser.parse_args()
setup_logging(info_level="warning")
data_root = Path("data/llm-srbench")
data_manifest = json.loads(Path("reproduction/dataset-manifest.json").read_text())
for item in data_manifest["files"]:
    assert hashlib.sha256((data_root / item["path"]).read_bytes()).hexdigest() == item["sha256"], item["path"]
credential = json.loads(args.credential_file.read_text())
endpoint = "https://api.bosspanel.top/v1"
assert credential["base_url"].rstrip("/") == endpoint
model = "commandcode-cliproxyapi/deepseek/deepseek-v4.1-flash"
session = requests.Session()
session.trust_env = False
response = session.get(f"{endpoint}/models", headers={"Authorization": f"Bearer {credential['api_key']}"}, timeout=30)
response.raise_for_status()
assert model in {item["id"] for item in response.json()["data"]}, model
cases = []
omitted = []
counts = {}
for dataset, split in DATASET_SPLITS.items():
    problems = load_problems(dataset, str(data_root))
    expected = {item["name"] for item in data_manifest["problems"] if item["split"] == split}
    loaded = {problem.equation_idx for problem in problems}
    assert len(loaded) == len(problems) and loaded <= expected
    counts[dataset] = len(loaded)
    omitted.extend({"dataset": dataset, "problem": name, "reason": "excluded by unmodified upstream loader"} for name in sorted(expected - loaded))
    for problem in problems:
        conditions = ["transform", "transform_anon"] if dataset == "lsrtransform" else ["synth"]
        for condition in conditions:
            cases.append({"id": f"{condition}--{dataset}--{problem.equation_idx}",
                          "condition": condition, "dataset": dataset, "problem": problem.equation_idx,
                          "anonymize": condition == "transform_anon"})
config = {
    "task_id": "SRH-DEEPSEEK-001", "upstream_revision": "67d57b5e6cbf67c14644797f3b788d0e75a9dd16",
    "dataset_revision": data_manifest["revision"], "provider": "deepseek", "model": model,
    "endpoint": endpoint, "thinking": {"type": "enabled"}, "reasoning_effort": "high",
    "max_tokens": 65536, "request_timeout_seconds": 900,
    "seed": 26091320, "split_random_state": 42, "validation_fraction": 0.2,
    "R": 1, "C": 1, "L": 30, "K": 1, "concurrency": 4,
    "process_threads": 2, "max_job_attempts": 1,
    "tools": ["statistics_analysis", "relationship_analysis", "read_skill", "evaluate_formula",
              "submit_formula", "constant_fit", "call_pysr", "call_sindy", "code_executor"],
    "counts": counts, "omitted": omitted, "cases": cases,
    "formal_paper_reproduction": False,
    "differences": ["DeepSeek v4.1 Flash via CPA replaces paper v4 Flash 0731",
                    "high thinking with 65536 maximum output tokens replaces paper 4096 output cap",
                    "original hardware allocation was not published; this run records local shared hardware"],
}
history = json.loads(Path("reproduction/acceptance-evidence/verification.json").read_text())["runs"]
average_prompt = sum(item["search_token_usage"]["prompt"] for item in history) / len(history) / 5
average_output = sum(item["search_token_usage"]["answer"] for item in history) / len(history) / 5
normal_requests = len(cases) * 30
estimate = {
    "normal_search_requests_max": normal_requests, "normal_final_judge_requests": len(cases),
    "client_attempts_per_search_request": 3, "client_attempts_per_final_judge_max": 9,
    "whole_job_automatic_retries": 0,
    "client_requests_max": normal_requests * 3 + len(cases) * 9,
    "search_output_tokens_extrapolated": normal_requests * average_output,
    "search_input_tokens_sensitivity": [normal_requests * average_prompt, normal_requests * average_prompt * 4],
    "cny_peak_uncached_estimate": [normal_requests * (average_prompt * 2 + average_output * 8) / 1e6,
                                   normal_requests * (average_prompt * 4 * 2 + average_output * 8) / 1e6],
    "price_source": "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/",
    "price_cny_per_million": {"uncached_input_peak": 2, "output_peak": 8},
    "note": "Extrapolation from three five-round trials, not a hard spending limit; upstream proxy retries and missing usage remain unknown",
}
args.output.parent.mkdir(parents=True, exist_ok=True)
assert not args.output.exists()
args.output.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
args.output.with_name("main-estimate.json").write_text(json.dumps(estimate, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"cases": len(cases), "counts": counts, "omitted": omitted, "estimate": estimate}, ensure_ascii=False))
