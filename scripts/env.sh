#!/usr/bin/env bash
# Activate the dp venv with CUDA libraries on LD_LIBRARY_PATH.
# Source this file:  source /mnt/c/Users/mohan/disease-prediction/scripts/env.sh
export PATH="$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$HOME/.venvs/dp"
export PATH="$VIRTUAL_ENV/bin:$PATH"

SP="$VIRTUAL_ENV/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib:$SP/nvidia/cuda_runtime/lib:$SP/nvidia/cufft/lib:$SP/nvidia/curand/lib:$SP/nvidia/cusolver/lib:$SP/nvidia/cusparse/lib:$SP/nvidia/cuda_cupti/lib:$SP/nvidia/cuda_nvrtc/lib:$SP/nvidia/nccl/lib:$SP/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"

# Training data lives on WSL ext4, not /mnt/c, for fast random IO.
export DP_DATA="$HOME/dp-data"
export DP_PROJECT="/mnt/c/Users/mohan/disease-prediction"

export TF_CPP_MIN_LOG_LEVEL=1
export TF_ENABLE_ONEDNN_OPTS=0