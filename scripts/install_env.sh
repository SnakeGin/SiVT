#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="${CONDA_EXE:-}"
CONDA_ROOT="${CONDA_ROOT%/bin/conda}"
if [[ -z "$CONDA_ROOT" ]]; then CONDA_ROOT="$HOME/miniconda3"; fi
ENV_NAME=sivt
while [[ $# -gt 0 ]]; do
    case "$1" in
        --conda-root) CONDA_ROOT="$2"; shift 2 ;;
        --env-name) ENV_NAME="$2"; shift 2 ;;
        -h|--help)
            printf 'Usage: bash scripts/install_env.sh [--conda-root PATH] [--env-name NAME]\n'
            exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
    printf 'Conda not found; pass --conda-root /path/to/miniconda3\n' >&2
    exit 2
fi
if [[ ! "$ENV_NAME" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    printf 'Use a simple environment name containing letters, digits, _ or -\n' >&2
    exit 2
fi
ENV_PREFIX="$CONDA_ROOT/envs/$ENV_NAME"
export CONDA_PKGS_DIRS="$CONDA_ROOT/pkgs"
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
export PIP_CACHE_DIR="$CONDA_ROOT/pip-cache"
export TMPDIR="$PROJECT_ROOT/.runtime/tmp"
mkdir -p "$TMPDIR" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    "$CONDA_ROOT/bin/conda" create --prefix "$ENV_PREFIX" --override-channels \
        -c conda-forge python=3.10 pip ffmpeg -y
fi
# pip 25.3 reports decord 0.6's legacy wheel tag as an unsupported platform.
"$ENV_PREFIX/bin/python" -m pip install --upgrade pip==24.3.1 'setuptools>=69,<76' wheel
"$ENV_PREFIX/bin/python" -m pip install torch==2.4.0 torchvision==0.19.0 \
    --index-url https://download.pytorch.org/whl/cu118
"$ENV_PREFIX/bin/python" -m pip install -r "$PROJECT_ROOT/requirements.txt"
"$ENV_PREFIX/bin/python" -m pip install --no-build-isolation -e "$PROJECT_ROOT"
"$ENV_PREFIX/bin/python" -m pip check
printf '\nEnvironment installed at %s\n' "$ENV_PREFIX"
printf 'Activate: source %s/bin/activate %s\n' "$CONDA_ROOT" "$ENV_PREFIX"
printf 'Check: python %s/scripts/check_setup.py\n' "$PROJECT_ROOT"
