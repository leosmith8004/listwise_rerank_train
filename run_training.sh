#!/bin/bash

ENV_NAME="rerank"
PYTHON_VERSION="3.9.21"
INPUT_FILE="requirements.txt"
WANDB_API_KEY="a7da156dc4a0fdacda6f4dbbbb86fb4affbdfc50"
export CUDA_VISIBLE_DEVICES=0,1,2,3 

echo "创建训练环境:${ENV_NAME} (Python:${PYTHON_VERSION})"
conda create --name "${ENV_NAME}" python=${PYTHON_VERSION} -y

echo "激活新环境"
conda activate ${ENV_NAME}

echo "从${INPUT_FILE}安装依赖"
pip install -r "${INPUT_FILE}"

echo "成功配置好环境,运行训练脚本"
wandb login "${WANDB_API_KEY}"
python train_grpo_.py
