# 构建仿真器

[English](../../getting_started/installation.md)

在 s223 上使用现有的 `simai` 环境。编译需要 Bash、CMake、C++17 编译器和锁定版本的 ns-3 子模块。请求级 CLI 需要 Python 3.10 或更高版本，并使用 PyYAML 读取 YAML 输入。

从 Inference 检出根目录初始化子模块，然后创建本轮运行目录并构建。

```bash
git submodule update --init --recursive
cd simulation
RUN="$PWD/tests/$(TZ=Asia/Shanghai date +%Y-%m-%d_%H-%M-%S)"
mkdir "$RUN"
CONDA=/home/s223/miniconda3/bin/conda
"$CONDA" run -n simai --no-capture-output \
  bash scripts/build.sh -c flowsim --build-dir "$RUN/build/flowsim" --jobs 4
"$CONDA" run -n simai --no-capture-output \
  bash scripts/build.sh -c ns3_bridge --build-dir "$RUN/build/ns3" --jobs 4
```

共享库位置见[构建选项](../configuration/build-options.md)。构建后可按[请求级快速开始](quickstart.md)运行场景，也可以直接运行能自行构建双后端的[调度回归](../../../tests/README.md)。

独立 SimCCL 流量规划器的用法见[随仓 SimCCL 文档](../../../SimCCL/README.md)。
