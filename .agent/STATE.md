# 工作区状态

## 当前任务

- SYMBOLIC-EVOLUTION-001（2026-11-26，已完成运行验证）：Fork 为 `scientific-intelligent-modelling/symbolicevolution`，上游为 `yuzhTHU/SRHarness@67d57b5e6cbf67c14644797f3b788d0e75a9dd16`，Python 包版本 1.0.8。原始数据位于 `data/llm-srbench/`，固定版本为 `nnheui/llm-srbench@4f22d48100d94125d3af1e7bd40897fcc7f9597d`；240 道题、全部数组和七份文件通过 `reproduction/validate_dataset.py` 检查，证据为 `reproduction/dataset-manifest.json`。HDF5 为 239063948 字节，SHA256 为 `28280168829ab788ee730d6843595140388af6ef826bbccbd18bb3e8fae42f94`，与用户更新凭据后读取的服务端 ETag 相同，Hugging Face 访问权限已确认。
- 当前环境：homelab Linux 6.8、Landlock ABI 4、CPython 3.12.12，Python 路径为父仓库 `.agent/work/SYMBOLIC-EVOLUTION-001/environment-cpython/bin/python`。全部 tools 依赖已安装且 `pip check` 通过，Python 与 Julia 版本分别保存在 `reproduction/requirements-tested.txt`、`reproduction/julia/`。iaaccn22–29 的 Linux 4.15/5.4 不能满足上游沙箱要求；原 Conda Python 缺少 `os.O_PATH`，已由当前 CPython 环境替代。九项真实工具通过，证据为 `reproduction/tool-verification.json`；33 项原生沙箱测试通过，原始输出为 `.agent/work/SYMBOLIC-EVOLUTION-001/validation/sandbox-tests-v2.log`。
- 已确认结果：运行源码 `9df1887`，配置 `reproduction/acceptance.json`，九项论文工具，seed 26091320、R1/C1/L5/K1、DeepSeek v4.1 Flash/high。Synth、Transform、匿名 Transform 三项原生 benchmark 均正常结束，耗时分别 111.55、66.64、126.29 秒，ID R² 为 0.999892、0.999791、0.102614；Synth OOD R² 为 0.994646。三项符号等价均为 False。匿名条件两项模型生成分析程序发生类型错误、内存不足，后续仍产生最终候选，完整错误保留在原生日志。
- 有效证据：原始候选、节点、工具和响应记录为 `.agent/work/SYMBOLIC-EVOLUTION-001/runs-001/`，原位归档；`reproduction/collect_evidence.py` 通过原生排序恢复五条时间记录，并重新计算三项最终指标，与原生结果一致。正式报告、逐分钟记录及未解决清单为 `reproduction/acceptance-evidence/`。论文模型与 30 轮预算不同，此处不能作为同条件分数复现；逐分钟 SYM/MIN 裁决、完整 EFF 和跨 seed STAB 保留 unresolved，未声称六轴正式就绪。上游最终裁决没有保存 Token 用量，该数量未知，未执行额外裁决请求。
- 下一步：当前请求没有剩余实验；源码、配置、输入版本和原始数据均保留在本机，已有 Core50 训练保持原配置。两个项目的同编号过程目录已原位归档，仍被当前环境引用的目录保持原位置。
