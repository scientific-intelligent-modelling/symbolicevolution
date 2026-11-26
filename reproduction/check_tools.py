import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from sr_harness.cli.benchmark import load_problems
from sr_harness.core import AgentContext
from sr_harness.runtime.landlock import landlock_abi
from sr_harness.skills import SkillManager
from sr_harness.tools import BaseTool
from sr_harness.utils import setup_logging


parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
setup_logging(info_level="info")
assert landlock_abi() >= 3
np.random.seed(26091320)
problem = next(item for item in load_problems("bio_pop_growth", str(args.data_root)) if item.equation_idx == "BPG0")
task = problem.create_task()
target = task.symbols[0]
features = task.symbols[1:]
data = {target: task.train_y, **{name: task.train_X[:, index] for index, name in enumerate(features)}}
context = AgentContext(
    data=data,
    target=target,
    args=argparse.Namespace(validation_fraction=0.2, split_by="random", split_random_state=42, skill_manager=SkillManager()),
)
program = (
    "import json, sys\nimport numpy as np\n"
    "data = json.load(sys.stdin)\n"
    f"values = np.asarray(data[{target!r}])\n"
    "print(json.dumps({'count': len(values), 'mean': float(np.mean(values))}))\n"
)
calls = [
    ("statistics_analysis", {}),
    ("relationship_analysis", {"variables": features, "n_folds": 3}),
    ("read_skill", {"name": "discover-symbolic-laws"}),
    ("evaluate_formula", {"f": f"a*{features[0]}+b", "fit": True}),
    ("submit_formula", {"f": f"a*{features[0]}+b", "fit": True}),
    ("constant_fit", {"eq": f"1.01*{features[0]}"}),
    ("call_sindy", {"x": features, "poly_degree": 2, "max_samples": 200}),
    ("code_executor", {"program": program}),
    ("call_pysr", {"binary_operators": ["+", "*"], "unary_operators": [], "x": features, "timeout": 10, "maxsize": 10, "max_samples": 100}),
]
results = []
for name, parameters in calls:
    started = time.monotonic()
    result = BaseTool.REGISTRY_DICT[name](context=context)(**parameters)
    assert result.ok, {"tool": name, "error": result.result_str}
    assert not result.result.get("exceptions"), {"tool": name, "exceptions": result.result.get("exceptions")}
    candidate = result.result.get("is_candidate", False)
    if name in {"evaluate_formula", "submit_formula", "call_sindy", "call_pysr"}:
        assert candidate and result.result["formula"], name
        for split in ("train", "validation"):
            assert np.isfinite(result.result["data_split_results"][split]["metrics"]["mse"]), name
    if name == "code_executor":
        decoded = json.loads(result.result["stdout"])
        assert decoded["count"] == len(task.train_y)
        assert np.isclose(decoded["mean"], np.mean(task.train_y))
    results.append({
        "tool": name, "seconds": time.monotonic() - started, "ok": result.ok,
        "is_candidate": candidate, "formula": result.result.get("formula"),
        "result_keys": list(result.result),
    })
    print(json.dumps(results[-1], ensure_ascii=False), flush=True)
report = {
    "problem": "BPG0", "input_split": "official_train_only", "seed": 26091320,
    "landlock_abi": landlock_abi(), "tools": results, "paid_requests": 0,
    "training_sha256": hashlib.sha256(np.ascontiguousarray(problem.train_samples).tobytes()).hexdigest(),
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
