import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo


def records(path, finished):
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    if finished:
        assert all(line.endswith("\n") for line in lines), path
    return [json.loads(line) for line in lines if line.endswith("\n")]


def usage_cost(usage, peak, cached):
    multiplier = 1 if peak else 0.5
    cache_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cache_tokens is None:
        cache_tokens = usage.get("prompt_cache_hit_tokens")
    if cached and cache_tokens is None:
        return None
    cache_tokens = cache_tokens if cached else 0
    return multiplier * ((usage["prompt_tokens"] - cache_tokens) * 2 + cache_tokens * 0.04 + usage["completion_tokens"] * 8) / 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-finished", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.output_root / "manifest.json").read_text())
    batch = json.loads((args.output_root / "batch-state.json").read_text())
    rows = []
    for case in manifest["config"]["cases"]:
        task = batch["tasks"].get(case["id"], {"status": "pending"})
        finished = task["status"] in {"complete", "unresolved", "error"}
        output = args.output_root / "tasks" / case["id"]
        native_root = output / case["id"]
        experiments = list(native_root.glob("experiments/*"))
        assert len(experiments) <= 1
        calls = records(experiments[0] / "api_calls.jsonl", finished) if experiments else []
        responses = records(experiments[0] / "response.jsonl", finished) if experiments else []
        tools = records(experiments[0] / "tool_calls.jsonl", finished) if experiments else []
        search_calls = [item for item in calls if item["type"] == "result"]
        packets = []
        reported_models = set()
        usage_missing = 0
        for call in search_calls:
            raw_responses = call["extra"].get("responses", [])
            if not raw_responses:
                usage_missing += 1
            for response in raw_responses:
                if response.get("model"):
                    reported_models.add(response["model"])
                if response.get("usage") is None:
                    usage_missing += 1
                else:
                    packets.append((call["timestamp"], response["usage"]))
            if raw_responses and all(response.get("usage") is not None for response in raw_responses):
                assert sum(response["usage"]["prompt_tokens"] for response in raw_responses) == call["token_usage"]["prompt"]
                assert sum(response["usage"]["completion_tokens"] for response in raw_responses) == call["token_usage"]["answer"]
        verification_path = native_root / "verification.json"
        verification = json.loads(verification_path.read_text()) if verification_path.exists() else None
        judge_calls = (verification or {}).get("symbolic_acc_evidence", {}).get("llm_requests", [])
        for call in judge_calls:
            if not call["provider_usage"]:
                usage_missing += 1
            for usage in call["provider_usage"]:
                if usage is None:
                    usage_missing += 1
                else:
                    packets.append((call["finished_at"], usage))
        prompt = sum(usage["prompt_tokens"] for _, usage in packets)
        completion = sum(usage["completion_tokens"] for _, usage in packets)
        assert all(usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] for _, usage in packets)
        reasoning = [(usage.get("completion_tokens_details") or {}).get("reasoning_tokens") for _, usage in packets]
        cached = [(usage.get("prompt_tokens_details") or {}).get("cached_tokens", usage.get("prompt_cache_hit_tokens")) for _, usage in packets]
        peak_uncached = sum(usage_cost(usage, True, False) for _, usage in packets)
        cache_adjusted = None if any(value is None for value in cached) else sum(usage_cost(usage, True, True) for _, usage in packets)
        timed_cost = None
        if all(value is not None for value in cached):
            timed_cost = 0
            for timestamp, usage in packets:
                date = datetime.fromtimestamp(timestamp, ZoneInfo("Asia/Shanghai"))
                peak = date.weekday() < 5 and (9 <= date.hour < 12 or 14 <= date.hour < 18)
                timed_cost += usage_cost(usage, peak, True)
        log_path = native_root / "native.log"
        retry_count = len(re.findall(r"Retrying DeepSeekAPI\(", log_path.read_text())) if log_path.exists() else 0
        row = {
            "id": case["id"], "dataset": case["dataset"], "problem": case["problem"], "status": task["status"],
            "reported_models": sorted(reported_models),
            "started_at": (verification or {}).get("started_at", task.get("started_at")),
            "finished_at": (verification or {}).get("finished_at"),
            "elapsed_seconds": (verification or {}).get("seconds", time.time() - task["started_at"] if task.get("started_at") else None),
            "search_seconds": verification["search_finished_at"] - verification["search_started_at"]
                if verification and verification.get("search_started_at") is not None else None,
            "search_calls": len(search_calls), "judge_calls": len(judge_calls), "client_retry_log_events": retry_count,
            "client_attempts_observed_estimate": len(search_calls) + len(judge_calls) + retry_count,
            "failed_search_calls": sum(not call["ok"] for call in search_calls),
            "failed_judge_calls": sum(not call["ok"] for call in judge_calls),
            "tool_failures": sum(not call["ok"] for call in tools),
            "last_progress": responses[-1]["progress"] if responses else None,
            "tokens": {"input": prompt, "output_including_reasoning": completion, "total": prompt + completion,
                       "reasoning_subset": sum(value for value in reasoning if value is not None),
                       "cached_input_subset": sum(value for value in cached if value is not None),
                       "missing_reasoning_breakdowns": sum(value is None for value in reasoning),
                       "missing_cache_breakdowns": sum(value is None for value in cached),
                       "missing_usage_responses": usage_missing},
            "official_cny_estimates": {"peak_uncached": peak_uncached, "offpeak_uncached": peak_uncached / 2,
                                       "peak_cache_adjusted": cache_adjusted,
                                       "at_response_time_cache_adjusted": timed_cost},
            "resources": (verification or {}).get("resources"),
            "id_metrics": (verification or {}).get("id_metrics"), "ood_metrics": (verification or {}).get("ood_metrics"),
            "symbolic_acc": (verification or {}).get("symbolic_acc"),
            "source_path": str(verification_path) if verification else str(native_root),
            "verification_sha256": hashlib.sha256(verification_path.read_bytes()).hexdigest() if verification else None,
        }
        rows.append(row)
    if args.require_finished:
        assert all(row["status"] in {"complete", "unresolved", "error"} for row in rows), "Experiments are still running"
        for row in rows:
            assert row["verification_sha256"] == batch["tasks"][row["id"]]["verification_sha256"]
            assert row["search_calls"] <= manifest["config"]["L"]
            evidence_path = args.output_root / "tasks" / row["id"] / "evidence/verification.json"
            evidence = json.loads(evidence_path.read_text())
            assert evidence["runs"][0]["final_metrics_replayed"]
        dataset = json.loads(Path("reproduction/dataset-manifest.json").read_text())
        for item in dataset["files"]:
            assert hashlib.sha256((Path("data/llm-srbench") / item["path"]).read_bytes()).hexdigest() == item["sha256"]
        assert max(row["started_at"] for row in rows) < min(row["finished_at"] for row in rows)
    report = {
        "source_revision": manifest["source_revision"], "config": manifest["config"], "hardware": manifest["hardware"],
        "report_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "updated_at": time.time(), "runs": rows,
        "validation": {"final_requested": args.require_finished,
                       "input_hashes_and_metrics_replay_checked": args.require_finished,
                       "parallel_start_span_seconds": max(row["started_at"] for row in rows) - min(row["started_at"] for row in rows)
                           if all(row["started_at"] is not None for row in rows) else None},
        "totals": {"search_calls": sum(row["search_calls"] for row in rows),
                   "judge_calls": sum(row["judge_calls"] for row in rows),
                   "tokens": {name: sum(row["tokens"][name] for row in rows) for name in rows[0]["tokens"]},
                   "peak_uncached_cny": sum(row["official_cny_estimates"]["peak_uncached"] for row in rows),
                   "at_response_time_cache_adjusted_cny": sum(row["official_cny_estimates"]["at_response_time_cache_adjusted"] for row in rows)
                       if all(row["official_cny_estimates"]["at_response_time_cache_adjusted"] is not None for row in rows) else None},
        "price_source": "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/",
        "notes": ["费用为官方价格折算，CPA上游实际费用未知；代理内部重试次数未知", "推理Token已经包含在输出Token内，缓存Token已经包含在输入Token内", "未返回用量的请求不计入已观察数量，并单独记录缺失", "请求时间折算采用响应时间，节假日差异需要按实际运行日期复核", "物理内存指标为GNU time记录的进程最大RSS，不能当作整台机器的使用量"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"runs": [{"id": row["id"], "status": row["status"], "progress": row["last_progress"], "tokens": row["tokens"]["total"]} for row in rows], "totals": report["totals"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
