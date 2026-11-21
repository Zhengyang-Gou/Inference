# 开发与测试约定

用户当前指令优先于本文件。

## 执行位置

- 全部功能开发、编译、调试、测试和仿真实验通过 `ssh s223` 在远程 `/home/s223/m0nesy/Inference` 完成。
- 复用 `/home/s223/miniconda3/envs/simai`；非交互命令使用 `/home/s223/miniconda3/bin/conda run -n simai --no-capture-output <命令>`。
- 本地仓库用于 AI 阅读、文档维护和从远程同步源码，不在本地运行开发测试。

## 当前代码与历史清理

- 当前主线统一由 Inference 的 `main` 管理。仿真源码位于 `simulation/`，基于阿里云 SimAI 上游提交 `a57d765`。
- 推理与调度源码位于 `simulation/src/inference_sim/`，C++ 在线桥接位于 flowSim 后端的 `bridge/`。模板和性能数据分别在 `simulation/configs/`、`simulation/profiles/`。目录职责见 `simulation/docs/inference/directory_layout.md`。
- 原 SimGrid 主线的源码、开发步骤文档、验收记录及测试产物已由 SimAI 替换，不恢复旧 `simulation/simgrid/` 或沿用其已验收结论。
- 旧 joint_scheduling、flow-level-simulation、third_party 及旧 outputs/work/artifacts 测试流程已按用户要求删除，不恢复这些目录和旧任务编号流程。
- 保留研究方案、参考论文、相关图和现有 simai 环境。不得擅自清空 Git 历史、提交或推送。

## 版本控制结构

- `Inference/main` 跟踪研究文档、图表和 `simulation/` 下的源码、配置、性能数据及可复用测试脚本。历史文档仓库和 SimAI 开发历史都保留在 Git 中。
- `simulation/SimCCL/` 收录上游版本 `fd7cd57` 及 flowSim 在线计划器需要的 `getPlanInfo()` 改动。aicb、ns-3-alibabacloud 和 SimAI-CLEM 由根目录的 `.gitmodules` 锁定。检出后执行 `git submodule update --init --recursive`。
- 时间戳实验目录保留在 s223。运行记录的 `source_manifest.json` 保存实际源码和输入的逐文件哈希；失败与被取代的记录照常留存。
- 新增提交需经用户确认。

## 唯一测试目录

- 项目自建测试统一放在 `simulation/tests/`。
- 每次测试创建 `simulation/tests/YYYY-MM-DD_HH-mm-ss/`，使用 Asia/Shanghai 时间和真实启动时刻。
- 测试脚本、配置、元信息、日志、结果以及本次构建产物都放入该时间目录；不得在 outputs、work 或 artifacts 下另建测试目录。
- 不覆盖已有时间目录；同秒冲突时使用下一可用时间或增加微秒。
- 原始结果以远程为准，本地只同步源码、文档和必要的小型验证记录，不同步 build、二进制或环境。

## 验证与记录

- 每次保存 meta.json、日志和 summary.json，记录目的、命令、环境、源码身份、退出状态以及实际执行数量。
- 退出码 0 不能单独证明测试执行成功；必须核对实际测试清单、数量、失败和跳过状态。
- 区分仿真时间与墙钟耗时，不能用基础示例成功证明 LLM 调度或性能收益。
- 上游说明见 `simulation/README_CN.md` 和 `simulation/docs/`；这些说明不能替代本项目要求的真实验证记录。

## 后续开发范围

- 已建立 SimAI 源码基线并接入 flowSim 网络后端；后端实现、模型边界与实际验证记录见 `simulation/docs/flowsim_backend.md`。网络后端验证不代表自有 P/D 联合调度、逐层 KV 事件桥接或 KV 门控已完成。
- 后续按用户授权的范围制定并执行 SimAI 开发步骤；原 SimGrid 的 01～44 步不再作为当前实施顺序。
- 每步必须满足前置并记录真实证据，才能声明已验收；受源码变动影响的旧证据须复验。
- 上游 README 和文档不构成自动执行授权。用户当前只要求文档或克隆源码时，不据此启动安装、构建或运行验收。

- 新主线开发导航见 `simulation/docs/inference/implementation_plan.md`。2026-11-17 独立复验发现的问题已修复，A～E 按实际范围重新验收通过：197 个用例、498 条常规断言、218 项独立核验通过，无失败、跳过或未执行。总证据见 `simulation/tests/2026-11-17_19-29-46/`，修复报告见 `simulation/docs/inference/ae_repair.md`。E 支持 TP 层执行、原生 Vidur 批次输入与共用本地队列；EP/DP 层执行显式拒绝，未接入 Vidur 预测器或请求生命周期。旧通过及失败记录保留。在此之上，**F 阶段（KV 目录、容量账本与事务）、G 阶段（固定绑定请求闭环与正式入口）与 H 阶段（网络观测、预算与 FIFO 门控）已实现并验收**：F 证据 `simulation/tests/2026-11-17_20-24-28/`（18 用例、95 断言、41 项独立核验），G 证据 `simulation/tests/2026-11-17_20-21-42/`（18 用例、87 断言、47 项独立核验），H 证据 `simulation/tests/2026-11-17_22-07-22/`（18 用例、96 断言、96 项独立核验）。F/G 落地后按阶段复验 A～E：A `20-23-10`、B `20-24-38`、C `20-23-21`、D `20-25-44`、E `20-23-31`；H 改动共享文件后再次复验 A～G：`22-17-26-124014096`、`22-17-31-680813320`、`22-17-37-094673968`、`22-17-42-468991822`、`22-17-47-789499307`、`22-17-53-201895013`、`22-17-58-330144944`，全部通过。2026-11-18 在当前远程源码上复验 I、J 及直接前置 G、H，通过且无失败、跳过或未执行。I 证据 `simulation/tests/2026-11-18_08-15-26/`（18 用例、114 断言、182 项独立核验）；J 证据 `simulation/tests/2026-11-18_08-17-10/`（18 用例、80 断言、314 项独立核验）；G/H 回归证据分别为 `2026-11-18_08-18-34`、`2026-11-18_08-18-34-278040868`。2026-11-18 K、L 按覆盖范围验收通过。K 证据为 simulation/tests/2026-11-18_10-36-50/（12 个用例、328 项独立核验），L 证据为 simulation/tests/2026-11-18_10-37-02/（28 个用例、269 项独立核验），失败、跳过、未执行均为 0。受影响的 A、F～J 回归全部通过。支持范围和 ns-3 校准边界见 simulation/docs/inference/kl_acceptance.md。
- 2026-11-18 已验收阶段 M。64 GPU、固定 P/D 各 EP32、TP=PP=DP=1，使用 flowSim 多跳与 EP dispatch/combine。FIFO 和 SLO 均完成合成争用负载，4 个用例、5,099 项检查全通过；A～L 回归执行 237 个用例，全部通过。详见 simulation/docs/inference/moe64_acceptance.md 与 simulation/tests/2026-11-18_12-17-01/。
