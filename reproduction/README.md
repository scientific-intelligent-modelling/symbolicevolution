# SRHarness 运行验证

源码来自 `yuzhTHU/SRHarness@67d57b5e6cbf67c14644797f3b788d0e75a9dd16`，Fork 保留上游历史和 MIT License。

- `acceptance.json`：DeepSeek v4.1 Flash、high、seed 26091320，R1/C1/L5/K1，九项论文工具，三种数据条件各一道题。
- `dataset-manifest.json`：官方数据版本、七份文件的 SHA256、240 道题的样本形状。
- `validate_dataset.py`：检查全部元数据、HDF5 数组、有限数值和哈希。
- `check_tools.py`、`tool-verification.json`：使用官方 BPG0 训练集验证九项真实工具。
- `run_acceptance.py`、`run_acceptance.sh`：调用上游 benchmark，保留原生搜索记录和最终评价。
- `requirements-tested.txt`：验证环境的 Python 依赖版本。
- `collect_evidence.py`、`acceptance-evidence/`：按照原生验证 MSE 顺序恢复五条时间记录，重新计算并核验三项最终指标，保存来源 SHA256 和未完成的六轴评价清单。
- `inspect_runs.py`：读取已有原生记录，显示模型轮次与工具执行状态。

## 环境与数据

使用支持 `os.O_PATH` 的 CPython 3.12。`code_executor` 保留 Landlock 与 seccomp 隔离，需要 Landlock ABI 至少为 3。本次 homelab 的 Linux 6.8 提供 ABI 4，iaaccn22–29 的 Linux 4.15/5.4 无法满足该要求。

数据保存于 `data/llm-srbench/`，来自 `nnheui/llm-srbench@4f22d48100d94125d3af1e7bd40897fcc7f9597d`。包含 Synth 129 道与 Transform 111 道；匿名条件复用 Transform 数组。原始数据受 Hugging Face 访问条件管理，数据文件由 Git 忽略。

在项目根目录创建环境并安装依赖：

```bash
mkdir -p .agent/work/SYMBOLIC-EVOLUTION-001/temporary
export TMPDIR="$PWD/.agent/work/SYMBOLIC-EVOLUTION-001/temporary"
python3.12 -m venv .venv
.venv/bin/pip install -r reproduction/requirements-tested.txt
export PYTHON_BIN="$PWD/.venv/bin/python"
export PYTHON_JULIAPKG_PROJECT="$PWD/.agent/work/SYMBOLIC-EVOLUTION-001/julia_env"
"$PYTHON_BIN" reproduction/validate_dataset.py --data-root data/llm-srbench --output .agent/work/SYMBOLIC-EVOLUTION-001/dataset-check.json
"$PYTHON_BIN" reproduction/check_tools.py --data-root data/llm-srbench --output .agent/work/SYMBOLIC-EVOLUTION-001/tool-check.json
```

PySR 首次运行会下载并编译真实 Julia 依赖。已下载的数据可以直接使用；重新获取数据需要在 Hugging Face 登录并获得访问权限。

## 模型验证

凭据从仓库外 `~/.config/symbolicarena/cpa-core50.json` 读取，字段为 `base_url`、`api_key`。脚本核验入口地址，只通过子进程环境传入密钥。接口为 `https://api.bosspanel.top/v1`。

```bash
PYTHON_BIN="$PWD/.venv/bin/python" bash reproduction/run_acceptance.sh \
  --output-root .agent/work/SYMBOLIC-EVOLUTION-001/runs-check
```

每次使用新的输出目录。`--case synth`、`--case transform`、`--case transform_anon` 可以单独验证相应条件。每项最多五轮搜索，搜索请求共最多 15 次正常响应；客户端每次最多三次尝试，公式裁决的重试另有上限。入口代理还可能执行上游重试。

输出包括输入与源码版本、原生日志、`nodes.jsonl`、`tool_calls.jsonl`、`response.jsonl`、候选公式及最终 ID/OOD 和符号评价。训练期间 Agent 仅获取官方训练数据，按固定 80%/20% 划分拟合与验证数据。最终模型沿用上游的验证 MSE 选择顺序。

本配置用于验证完整运行流程。论文主配置为 30 轮、DeepSeek v4 Flash 0731；当前模型及搜索预算不同，结果不能作为论文分数的同条件复现。三项单种子验证也不能提供完整六轴评测。

## 已验证结果

2026-11-26，运行源码为 `9df1887`，九项真实工具与 33 项原生沙箱测试通过。三项原生 benchmark 均正常结束，完整原始记录保存在 `.agent/work/SYMBOLIC-EVOLUTION-001/runs-001/`。

| 条件 | 题目 | 搜索轮次 | 总耗时（秒） | ID R² | OOD R² | 符号等价 |
|---|---|---:|---:|---:|---:|---|
| Synth | BPG0 | 5 | 111.55 | 0.999892 | 0.994646 | 否 |
| Transform | II.6.15b_1_0 | 5 | 66.64 | 0.999791 | 无官方分区 | 否 |
| Transform Anon | II.6.15b_1_0 | 5 | 126.29 | 0.102614 | 无官方分区 | 否 |

耗时包含模型搜索和最终评价。匿名条件的两次模型生成分析程序出现类型错误、内存不足，错误已返回给 Agent 并保留；后续搜索仍成功生成候选和最终结果。当前结果只说明流程能够完成，五轮下三项均未恢复等价公式。

逐分钟记录严格使用该时刻已经产生的候选。前期没有候选的时间点保留为空，不能用结束公式补充。SYM/MIN 的逐分钟裁决、EFF 完整评分和跨 seed STAB 明确登记为 unresolved；上游最终裁决的 Token 用量没有写入原生 benchmark 文件，该字段也保留为未知。

## 本机五项并行与用量统计

`pilot5-deepseek.json` 选择 BPG0、CRK0、MatSci0、PO0、II.6.15b_1_0，每项最多30轮，一次运行，五项并行。内部使用固定seed26091320，无多种子重复。调用 CPA DeepSeek v4.1 Flash/high，单次输出上限65536。源码兼容官方物理公式的 `Abs` 名称，最终裁决保存逐请求原始用量。模型版本与输出上限均在配置中记录。

```bash
PYTHON_BIN="$PWD/../.agent/work/SYMBOLIC-EVOLUTION-001/environment-cpython/bin/python" \
  bash reproduction/run_main.sh --output-root .agent/work/SRH-DEEPSEEK-001/pilot5
```

相同源码、配置和数据可以继续读取同一结果目录，已完成项目按SHA256核验后跳过；失败项目保留原始记录，不自动重跑。原生进程出错时保留其按验证MSE选择的候选和执行错误，不能按测试分数选择其他公式。三项执行错误会停止剩余队列。

```bash
../.agent/work/SYMBOLIC-EVOLUTION-001/environment-cpython/bin/python \
  reproduction/report_usage.py .agent/work/SRH-DEEPSEEK-001/pilot5 \
  --output .agent/work/SRH-DEEPSEEK-001/usage-live.json
```

`report_usage.py` 根据原始API响应核验输入、输出、推理子集和缓存子集，读取GNU time保存的进程CPU时间、最大RSS与总耗时，并按官方价格折算费用。推理Token已经包含在输出Token内，缓存Token已经包含在输入Token内。该费用估计与CPA上游实际扣费分别记录；未知用量和代理内部重试不视为零。完成后可加入 `--require-finished` 生成正式统计。

本次原始记录与控制状态位于 `.agent/work/SRH-DEEPSEEK-001/pilot5/`。机器为homelab，完整CPU描述、可用核心和物理内存写入批次 `manifest.json`；整项实验未额外设置CPU或内存配额，沙箱保持原生限制。逐分钟证据仍沿用前述明确的未完成评分清单。

五项于2026-11-26并行完成，均执行30轮。正式统计为 [pilot5-results.json](pilot5-results.json)，原生运行源码为 `0468595`。五项启动时间相差0.004秒，实验执行总时间约16分钟。

| 题目 | 总耗时（分钟） | 输入Token | 输出Token（含推理） | 官方价格折算（元） | 符号等价 |
|---|---:|---:|---:|---:|---|
| BPG0 | 12.54 | 1,115,259 | 96,931 | 0.480 | 否 |
| CRK0 | 11.47 | 1,198,863 | 64,375 | 0.450 | 否 |
| MatSci0 | 16.00 | 1,037,784 | 67,189 | 0.426 | 否 |
| PO0 | 11.33 | 953,063 | 58,407 | 0.346 | 否 |
| II.6.15b_1_0 | 7.14 | 794,792 | 32,223 | 0.206 | 是 |

共150次搜索请求、5次最终裁决，5,418,886 Token，其中输入5,099,761、输出319,125；缓存输入4,559,232，推理输出230,680，两个子集分别已经计入输入和输出。全部响应的用量字段齐全，并与原生计数一致。按当时官方空闲时段价格和实际缓存命中折算合计1.9082元，CPA实际扣费未知。五项进程最大RSS分别约0.968、1.014、1.024、0.994、0.707 GiB，CPU时间合计998.81秒；这些值描述观察到的进程消耗。

API错误与客户端重试均为0。Agent工具执行错误共15次，原始错误和后续候选均保留。59条时间记录重新计算了全部终态ID/OOD，与原生结果一致；七份数据文件SHA256保持不变。当前五项属于运行与消耗检查，不能据此复现论文全量分数；逐分钟六轴缺失项在各任务 `evidence/unresolved.json` 中明确记录。
