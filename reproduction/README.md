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
