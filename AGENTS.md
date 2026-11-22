# 开发与测试约定

用户当前指令优先于本文件。

## 执行位置

- 全部功能开发、编译、调试、测试和仿真实验通过 `ssh s223` 在远程 `/home/s223/m0nesy/Inference` 完成。
- 复用 `/home/s223/miniconda3/envs/simai`；非交互命令使用 `/home/s223/miniconda3/bin/conda run -n simai --no-capture-output <命令>`。
- 本地工作区只有 `/Users/m0nesy/Postgraduate/Inference-results`，用于浏览实验结果。本地不存在源码副本，实现问题一律以本目录为准。
- 开始前阅读本文件并检查 `git status`，保留已有改动。

## 文档归属

- 开发文档——架构、目录职责、开发规则、接口、实现计划、验证方案、阶段验收——只写在 `simulation/docs/inference/`，随 `main` 提交。这里是代码与开发文档的唯一真源。
- 阶段验收结论追加到 `simulation/docs/inference/acceptance_log.md`，不在本文件堆叠证据链。
- 每轮运行报告写在 `simulation/tests/<运行ID>/publication/report.md`，随原始证据保留。是否同步到结果仓库，按结果仓库 `AGENTS.md` 的收录判据决定。
- 本文件只写规则，不记录某轮跑出了什么数。

## 当前代码与历史清理

- 当前主线统一由 Inference 的 `main` 管理。仿真源码位于 `simulation/`，基于阿里云 SimAI 上游提交 `a57d765`。
- 推理与调度源码位于 `simulation/src/inference_sim/`，C++ 在线桥接位于 flowSim 后端的 `bridge/`。模板和性能数据分别在 `simulation/configs/`、`simulation/profiles/`。目录职责见 `simulation/docs/inference/directory_layout.md`。
- 原 SimGrid 主线的源码、开发步骤文档、验收记录及测试产物已由 SimAI 替换，不恢复旧 `simulation/simgrid/` 或沿用其已验收结论。
- 旧 joint_scheduling、flow-level-simulation、third_party 及旧 outputs/work/artifacts 测试流程已按用户要求删除，不恢复这些目录和旧任务编号流程。
- 保留研究方案、参考论文、相关图和现有 simai 环境。不得清空 Git 历史；提交和推送前先核对 `git status` 与待推提交范围，告知用户后再执行。

## 版本控制结构

- `Inference/main` 跟踪研究文档、图表和 `simulation/` 下的源码、配置、性能数据及可复用测试脚本，是代码与开发文档的唯一真源，必须与 `origin/main` 保持一致。
- `simulation/SimCCL/` 收录上游版本 `fd7cd57` 及 flowSim 在线计划器需要的 `getPlanInfo()` 改动。aicb、ns-3-alibabacloud 和 SimAI-CLEM 由根目录的 `.gitmodules` 锁定。检出后执行 `git submodule update --init --recursive`。
- 时间戳实验目录保留在 s223。运行记录的 `source_manifest.json` 保存实际源码和输入的逐文件哈希；失败与被取代的记录照常留存。
- 源码主线在 `main` 上提交并推送；远端 `main` 落后于工作区时先补提交，不留长期未推送的提交。实验结果使用同一个 GitHub 仓库中独立历史的 `experiment-results` 分支，两条历史不做 merge。

## 唯一测试目录

- 项目自建测试统一放在 `simulation/tests/`。
- 每次测试创建 `simulation/tests/YYYY-MM-DD_HH-mm-ss/`，使用 Asia/Shanghai 时间和真实启动时刻。
- 测试脚本、配置、元信息、日志、结果以及本次构建产物都放入该时间目录；不得在 outputs、work 或 artifacts 下另建测试目录。
- 不覆盖已有时间目录；同秒冲突时使用下一可用时间或增加微秒。
- 原始证据以远端运行目录为准。配置、日志、原始数据、构建产物和源码身份清单保留在服务器。
- 体积按以下规则收敛，避免目录失控：
  - `build/` 是本轮编译产物，可由 `build.sh` 重建，一轮结束即可删除，不长期保留。
  - 单轮 `results/` 超过 500 MB 时打包为 `results.tar.gz` 并删除原目录；打包后必须核对 tar 条目数与原文件数一致，再删。
  - 已有 `publication/report.md` 的轮次保留；没有报告且已被取代的中间尝试，确认无引用后可整轮删除。

## 实验报告与图表归档

1. 每轮实验结束后，在对应的 `simulation/tests/<运行ID>/publication/` 生成 `report.md` 和 `figures/`。沿用该轮运行 ID，保留原始证据。失败或中止也写报告，没有可绘制的数据时注明。
2. 报告记录远端原始目录、实际配置和运行状态、关键指标及单位、源码 HEAD 和 `source_manifest.json` 的 SHA256。工作区有改动时注明。按原始数据制图，Markdown 使用相对路径引用图表。
3. 本地只同步报告和选定图表。收录判据、目录结构和检查方式见结果仓库根目录的 `AGENTS.md`；不满足判据的轮次只留在远端，不复制到本地。
4. 从本地按任务授权将交付物提交并推送到 `Zhengyang-Gou/Inference` 的 `experiment-results`，核对 GitHub 分支指向的提交。源码主线的发布独立处理。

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
- 阶段 A～M 的验收证据、用例数与独立核验数统一记在 `simulation/docs/inference/acceptance_log.md`，本文件不再逐条复述。
