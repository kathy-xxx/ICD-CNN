#!/bin/bash

HOME_DIR="$HOME/ICD-CNN"

export PYTHONPATH="$HOME_DIR:$PYTHONPATH"

python "$HOME_DIR/learn/training.py" \
  "$HOME_DIR/mimicdata/mimic4_icd9/train_full.csv" \
  "$HOME_DIR/mimicdata/mimic4_icd9/vocab.csv" \
  full conv_attn 200 \
  --filter-size 10 \
  --num-filter-maps 50 \
  --dropout 0.2 \
  --patience 10 \
  --lr 0.0001 \
  --public-model \
  --test-model "$HOME_DIR/saved_models/conv_attn_Jul_19_18:11:13/model_best_prec_at_8.pth" \
  --dataset mimic4_icd9 \
  --gpu
