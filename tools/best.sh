#!/usr/bin/env bash
# The advisor reads only verified snapshots. Training never changes the selected model.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
# DDZ_PYTHON wins. Otherwise use the README's project .venv, then the original location.
python_bin=${DDZ_PYTHON:-}
if [[ -z "$python_bin" ]]; then
    python_bin=/root/.venvs/ddz/bin/python
    if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; fi
fi
if [[ ! -x "$python_bin" ]]; then
    echo "找不到斗地主运行环境 $python_bin。请按 README 在项目根目录创建 .venv，或用 DDZ_PYTHON 指定 Python 路径。" >&2
    exit 1
fi
if [[ -n "${DDZ_CHECKPOINT:-}" && "$DDZ_CHECKPOINT" != recommended && ! -f "$DDZ_CHECKPOINT" ]]; then
    echo "没有找到指定的模型文件 $DDZ_CHECKPOINT，请检查路径或取消 DDZ_CHECKPOINT 设置。" >&2
    exit 1
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$python_bin" -m ddz.cli.advisor --checkpoint "${DDZ_CHECKPOINT:-recommended}" "$@"
