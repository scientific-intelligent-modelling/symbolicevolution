import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("output_root", type=Path)
args = parser.parse_args()
for case in sorted(path for path in args.output_root.iterdir() if path.is_dir()):
    responses = []
    calls = []
    for path in case.glob("experiments/*/response.jsonl"):
        responses.extend(json.loads(line) for line in path.read_text().splitlines())
    for path in case.glob("experiments/*/tool_calls.jsonl"):
        calls.extend(json.loads(line) for line in path.read_text().splitlines())
    print(json.dumps({
        "case": case.name,
        "responses": len(responses),
        "last_progress": responses[-1]["progress"] if responses else None,
        "calls": [{"name": item["name"], "ok": item["ok"], "error": item["result"].get("error"),
                   "candidate": item["result"].get("is_candidate", False)} for item in calls],
        "finished": (case / "verification.json").exists(),
    }, ensure_ascii=False))
