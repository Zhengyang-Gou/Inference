# 仿真回归

在服务器上从 `simulation/` 运行调度回归。首次检出后，从仓库根目录执行 `git submodule update --init --recursive`。

```bash
/home/s223/miniconda3/bin/conda run -n simai --no-capture-output \
  python -B tests/scheduling/run.py --jobs 8
```

脚本在实际启动时创建上海时间目录 `tests/YYYY-MM-DD_HH-mm-ss/`，构建 flowSim 和 ns-3，再执行调度回归。已有本次源码对应的构建时，可加 `--build-dir "$RUN/build"` 复用其中的 `flowsim/` 和 `ns3/`。

- 单测覆盖窗口绑定、优先级、两端水位、防饥饿、分页内存、求解耗时、已取消事件和异常退出时的引擎清理。
- CLI 检查覆盖双后端的固定与轮询基线，以及 `least_loaded` / `window_joint` 和 `ready` / `edf` / `p_ffls` 的组合。
- 边界及兼容性用例复用原验收的分页 OOM、优先级分层、显存紧张时暂缓、在途超时清理、DWRR 和 Stage K/L 双分片用例。预期的 OOM 与超时会检查请求状态、资源释放和退出码。双后端同时检查已完成请求的定时器不会延长全程 Goodput 窗口。

`scheduling/` 下的脚本和合成夹具随 Git 检出。每次执行会在本轮目录保存脚本快照、输入、`meta.json`、`summary.json`、`source_manifest.json`、逐用例日志及 `publication/report.md`。退出码为 0 时仍可在摘要核对实际执行和通过数量。时间戳目录由 Git 忽略。
