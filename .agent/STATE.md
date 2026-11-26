# 工作区状态

## 当前任务

- SYMBOLIC-EVOLUTION-001（2026-11-26，进行中）：Fork 为 `scientific-intelligent-modelling/symbolicevolution`，上游为 `yuzhTHU/SRHarness@67d57b5e6cbf67c14644797f3b788d0e75a9dd16`，Python 包版本 1.0.8。原始数据位于 `data/llm-srbench/`，固定版本为 `nnheui/llm-srbench@4f22d48100d94125d3af1e7bd40897fcc7f9597d`；240 道题、全部数组和七份文件已经通过 `reproduction/validate_dataset.py` 检查，证据为 `reproduction/dataset-manifest.json`。HDF5 为 239063948 字节，SHA256 为 `28280168829ab788ee730d6843595140388af6ef826bbccbd18bb3e8fae42f94`，与用户更新凭据后读取的服务端 ETag 相同，Hugging Face 访问权限已确认。
- 当前环境：homelab Linux 6.8、Landlock ABI 4、CPython 3.12.12，Python 路径为父仓库 `.agent/work/SYMBOLIC-EVOLUTION-001/environment-cpython/bin/python`。全部 tools 依赖已安装且 `pip check` 通过，版本保存在 `reproduction/requirements-tested.txt`。iaaccn22–29 的 Linux 4.15/5.4 不能满足上游沙箱要求；原 Conda Python 缺少 `os.O_PATH`，由当前 CPython 环境替代。八项真实工具和 33 项原生沙箱测试已通过，PySR 正在初始化 Julia。过程证据为 `.agent/work/SYMBOLIC-EVOLUTION-001/validation/`，原始失败日志保留。
- 当前方案与下一步：采用 `reproduction/acceptance.json` 的九项论文工具，对 Synth、Transform、匿名 Transform 各验证一道真实题目，seed 26091320、R1/C1/L5/K1、DeepSeek v4.1 Flash/high；论文为其他模型与 30 轮，此处仅验证运行流程。尚未发出模型请求，完成 PySR 检查后执行 `reproduction/run_acceptance.sh`，保留原生候选、请求用量与最终 ID/OOD。单种子与三项验证不能构成完整六轴结果。父仓库保存 Fork 与 CPU 内核检查证据；两个项目的过程目录均保持活动状态，已有 Core50 训练保持原配置。
