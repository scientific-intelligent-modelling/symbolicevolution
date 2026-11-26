import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import sr_harness_engine as engine

from sr_harness.cli.benchmark import anonymize_problem, compute_metrics, load_problems
from sr_harness.core.search import json_value
from sr_harness.utils import setup_logging


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(json.dumps(json_value(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recover_partial(case, native_root):
    paths = list(native_root.glob("experiments/*/result.json"))
    if not paths:
        return {"expression": None, "id_metrics": None, "ood_metrics": None}
    assert len(paths) == 1
    result = json.loads(paths[0].read_text())
    best = result.get("best_candidate")
    if best is None:
        return {"expression": None, "id_metrics": None, "ood_metrics": None}
    formula = result["candidates"][best]["formula"]
    problem = next(item for item in load_problems(case["dataset"], "data/llm-srbench") if item.equation_idx == case["problem"])
    if case["anonymize"]:
        problem = anonymize_problem(problem)

    def evaluate(samples):
        if samples is None:
            return None
        prediction = np.asarray(engine.parse(formula).eval({name: samples[:, index]
                                for index, name in enumerate(problem.symbols) if index}), dtype=float).reshape(-1)
        prediction = np.broadcast_to(prediction, (len(samples),))
        return compute_metrics(prediction, samples[:, 0])

    return {"expression": formula, "id_metrics": evaluate(problem.test_samples),
            "ood_metrics": evaluate(problem.ood_test_samples),
            "partial_native_state": str(paths[0]), "partial_native_state_sha256": sha256(paths[0])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("reproduction/pilot5-deepseek.json"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--credential-file", type=Path, default=Path.home() / ".config/symbolicarena/cpa-core50.json")
    parser.add_argument("--case-id", nargs="+")
    args = parser.parse_args()
    setup_logging(info_level="warning")
    config = json.loads(args.config.read_text())
    selected = [case for case in config["cases"] if args.case_id is None or case["id"] in args.case_id]
    assert selected and (args.case_id is None or len(selected) == len(args.case_id))
    credential = json.loads(args.credential_file.read_text())
    assert credential["base_url"].rstrip("/") == config["endpoint"].rstrip("/")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip(), "Commit source changes before running"
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock_file = (args.output_root / "controller.lock").open("a")
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = args.output_root / "batch-state.json"
    manifest_path = args.output_root / "manifest.json"
    manifest = {
        "source_revision": revision, "config_sha256": sha256(args.config),
        "dataset_manifest_sha256": sha256(Path("reproduction/dataset-manifest.json")),
        "config": config, "python": sys.executable,
        "hardware": {"hostname": platform.node(), "kernel": platform.release(), "python_version": platform.python_version(),
                     "logical_cpus": os.cpu_count(), "available_cpu_ids": sorted(os.sched_getaffinity(0)),
                     "host_memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                     "cpu_description": json.loads(subprocess.check_output(["lscpu", "-J"], text=True)),
                     "whole_job_cpu_quota": None, "whole_job_memory_quota": None},
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        for field in ("source_revision", "config_sha256", "dataset_manifest_sha256"):
            assert previous[field] == manifest[field], field
    else:
        write_json(manifest_path, manifest)
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "created_at": time.time(), "tasks": {}, "source_revision": revision, "expected_tasks": len(config["cases"]),
    }
    shared_lock = threading.Lock()
    stop_event = threading.Event()
    work = queue.Queue()
    for case in selected:
        previous = state["tasks"].get(case["id"])
        if previous and previous["status"] in {"complete", "unresolved", "error"}:
            if previous.get("verification_path"):
                assert sha256(Path(previous["verification_path"])) == previous["verification_sha256"]
            continue
        work.put(case)
    environment = os.environ.copy()
    environment.update({
        "DEEPSEEK_API_KEY": credential["api_key"], "DEEPSEEK_ENDPOINT": config["endpoint"],
        "DEEPSEEK_REQUEST_TIMEOUT_SECONDS": str(config["request_timeout_seconds"]),
        "DEEPSEEK_EXTRA_BODY": json.dumps({"thinking": config["thinking"], "reasoning_effort": config["reasoning_effort"]}),
        **{name: str(config["process_threads"]) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "JULIA_NUM_THREADS")},
    })

    def update(case, item):
        with shared_lock:
            state["tasks"][case["id"]] = item
            state["updated_at"] = time.time()
            state["counts"] = dict(Counter(task["status"] for task in state["tasks"].values()))
            write_json(state_path, state)
        print(json.dumps({"task": case["id"], "status": item["status"], "counts": state["counts"]}), flush=True)

    def run_case(case):
        output = args.output_root / "tasks" / case["id"]
        native_root = output / case["id"]
        resources_path = output / "process-resources.json"
        execution_path = output / "execution.json"
        if not output.exists():
            native_root.mkdir(parents=True)
            write_json(output / "manifest.json", {**manifest, "config": {**config, "cases": [case]}})
            command = [
                "/usr/bin/time", "--quiet", "-f",
                '{"peak_process_rss_kib":%M,"user_seconds":%U,"system_seconds":%S,"elapsed_seconds":%e,"exit_code":%x}',
                "-o", str(resources_path.resolve()), str(Path(sys.executable).with_name("sr-harness")), "benchmark",
                "--algorithm", "sr_harness", "--datasets", case["dataset"], "--problem_names", case["problem"],
                "--data_root", str(Path("data/llm-srbench").resolve()), "--save_path", str(native_root.resolve()),
                "--seed", str(config["seed"]), "--llm_provider", config["provider"], "--llm_model", config["model"],
                "--llm_max_tokens", str(config["max_tokens"]), "--validation_fraction", str(config["validation_fraction"]),
                "--split_random_state", str(config["split_random_state"]),
                "-R", str(config["R"]), "-C", str(config["C"]), "-L", str(config["L"]), "-K", str(config["K"]),
                "--tools", *config["tools"], "--debug",
            ]
            if case["anonymize"]:
                command.append("--anonymize")
            started = time.time()
            with (native_root / "native.log").open("w") as log:
                process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                execution = {"started_at": started, "pid": process.pid, "task": case}
                write_json(execution_path, execution)
                update(case, {"status": "running", **execution, "path": str(output)})
                returncode = process.wait()
            execution.update({"finished_at": time.time(), "returncode": returncode})
            write_json(execution_path, execution)
        else:
            execution = json.loads(execution_path.read_text())
            if "returncode" not in execution:
                assert not Path(f"/proc/{execution['pid']}").exists(), "Previous experiment process is still running"
                resources = json.loads(resources_path.read_text())
                execution.update({"finished_at": execution["started_at"] + resources["elapsed_seconds"], "returncode": resources["exit_code"]})
                write_json(execution_path, execution)
            returncode = execution["returncode"]
        result_path = native_root / "results" / f"{case['dataset']}_{case['problem']}.jsonl"
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        verification = {
            "case": case["id"], "problem": case["problem"], "anonymize": case["anonymize"],
            **execution, "seconds": execution["finished_at"] - execution["started_at"],
            "source_revision": revision, "resources": json.loads(resources_path.read_text()),
        }
        if returncode == 0 and result is not None and "error" not in result:
            verification.update({"expression": result["discovered_expression"],
                                 **{name: result.get(name) for name in ("id_metrics", "ood_metrics", "symbolic_acc", "symbolic_acc_detail",
                                     "symbolic_acc_evidence", "judge_token_usage", "search_started_at", "search_finished_at")},
                                 "result_path": str(result_path), "result_sha256": sha256(result_path)})
            judged = result.get("symbolic_acc_evidence", {}).get("llm_judgement", {}).get("equivalent")
            status = "complete" if isinstance(judged, bool) else "unresolved"
        else:
            verification.update({**recover_partial(case, native_root), "symbolic_acc": None,
                                 "symbolic_acc_detail": "native execution failed; partial native selection retained",
                                 "search_finished_at": execution["finished_at"], "execution_error": result.get("error") if result else "native process did not write benchmark result"})
            status = "error"
        verification["status"] = status
        verification_path = native_root / "verification.json"
        write_json(verification_path, verification)
        nodes = list(native_root.glob("experiments/*/nodes.jsonl"))
        if nodes:
            evidence_path = output / "evidence"
            if not (evidence_path / "verification.json").exists():
                with (output / "evidence.log").open("a") as log:
                    subprocess.run([sys.executable, "reproduction/collect_evidence.py", str(output), "--output", str(evidence_path)],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            write_json(output / "unresolved.json", {"case": case, "reason": "no native search nodes; expression provenance unavailable"})
        update(case, {"status": status, "verification_path": str(verification_path),
                      "verification_sha256": sha256(verification_path), "path": str(output), "returncode": returncode})
        with shared_lock:
            if sum(task["status"] == "error" for task in state["tasks"].values()) >= 3:
                stop_event.set()

    def worker():
        while not stop_event.is_set():
            try:
                case = work.get_nowait()
            except queue.Empty:
                return
            try:
                run_case(case)
            except BaseException:
                stop_event.set()
                raise

    with ThreadPoolExecutor(max_workers=config["concurrency"]) as pool:
        futures = [pool.submit(worker) for _ in range(config["concurrency"])]
        for future in futures:
            future.result()
    state["controller_finished_at"] = time.time()
    state["remaining_selected"] = work.qsize()
    write_json(state_path, state)
    assert not stop_event.is_set(), "Batch stopped after execution failures; inspect native evidence"


if __name__ == "__main__":
    main()
