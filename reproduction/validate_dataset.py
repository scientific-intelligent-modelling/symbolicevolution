import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
expected_counts = {
    "lsr_synth_bio_pop_growth": 24,
    "lsr_synth_chem_react": 36,
    "lsr_synth_matsci": 25,
    "lsr_synth_phys_osc": 44,
    "lsr_transform": 111,
}
samples_path = args.data_root / "lsr_bench_data.hdf5"
files = [args.data_root / "README.md", samples_path]
problems = []
with h5py.File(samples_path, "r") as samples:
    for split, count in expected_counts.items():
        paths = list((args.data_root / "data").glob(f"{split}-*.parquet"))
        assert len(paths) == 1, split
        files.extend(paths)
        frame = pd.read_parquet(paths[0])
        assert len(frame) == count and frame["name"].is_unique, split
        for entry in frame.to_dict(orient="records"):
            name = entry["name"]
            group = (
                f"lsr_transform/{name}" if split == "lsr_transform"
                else f"lsr_synth/{split.removeprefix('lsr_synth_')}/{name}"
            )
            shapes = {}
            expected_splits = {"train", "test"} if split == "lsr_transform" else {"train", "test", "ood_test"}
            assert set(samples[group]) == expected_splits, group
            for sample_split in sorted(expected_splits):
                values = samples[group][sample_split][...]
                assert values.ndim == 2 and len(values) > 0, group
                assert values.shape[1] == len(entry["symbols"]), group
                assert np.isfinite(values).all(), group
                shapes[sample_split] = list(values.shape)
            problems.append({"split": split, "name": name, "n_features": len(entry["symbols"]) - 1, "shapes": shapes})
file_records = []
for path in sorted(files):
    digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    file_records.append({"path": str(path.relative_to(args.data_root)), "size": path.stat().st_size, "sha256": digest})
assert next(item["sha256"] for item in file_records if item["path"] == "lsr_bench_data.hdf5") == "28280168829ab788ee730d6843595140388af6ef826bbccbd18bb3e8fae42f94"
report = {
    "repository": "nnheui/llm-srbench",
    "revision": "4f22d48100d94125d3af1e7bd40897fcc7f9597d",
    "counts": expected_counts,
    "total_problems": len(problems),
    "files": file_records,
    "problems": problems,
}
assert len(problems) == 240
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps({"total_problems": len(problems), "files": len(files), "total_bytes": sum(item["size"] for item in file_records), "output": str(args.output)}))
