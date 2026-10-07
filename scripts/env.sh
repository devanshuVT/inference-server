# Source from bash; all caches and the managed Python stay inside this project.
export INFERENCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$INFERENCE_ROOT/bin:$INFERENCE_ROOT/.tools/usr/bin:$PATH"
export HF_HOME="$INFERENCE_ROOT/.cache"
export UV_CACHE_DIR="$HF_HOME/uv"
export UV_PYTHON_INSTALL_DIR="$INFERENCE_ROOT/.python"
export UV_LINK_MODE=hardlink
export XDG_CACHE_HOME="$HF_HOME/xdg"
export TORCH_HOME="$HF_HOME/torch"
export TRITON_CACHE_DIR="$HF_HOME/triton"
export CUDA_CACHE_PATH="$HF_HOME/cuda"
export TMPDIR="$HF_HOME/tmp"
export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}"
export MODEL_REVISION="${MODEL_REVISION:-989aa7980e4cf806f80c7fef2b1adb7bc71aa306}"
export DEVICE="${DEVICE:-cuda:0}"
mkdir -p "$TMPDIR" "$INFERENCE_ROOT/logs"
cd "$INFERENCE_ROOT"
