#!/bin/sh
set -e
python src/predict.py \
    --eval_root /tcdata \
    --output_dir /work \
    --model_dir /app/model_artifacts \
    --skip_plots
