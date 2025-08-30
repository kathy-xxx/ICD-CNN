#!/bin/bash

HOME_DIR="$HOME/ICD-CNN"

export PYTHONPATH="$HOME_DIR:$PYTHONPATH"

python "$HOME_DIR/learn/training.py" \
  "$HOME_DIR/mimicdata/mimic4_icd9/train_full.csv" \
  "$HOME_DIR/mimicdata/mimic4_icd9/vocab.csv" \
  full multi_res_cnn_bilstm 200 \
  --filter-sizes "3,5,9,15,19,25" \
  --conv-layers 1 \
  --num-filter-maps 100 \
  --embed-size 100 \
  --dropout 0.2 \
  --patience 10 \
  --lr 0.0001 \
  --lstm-hidden 128 \
  --public-model \
  --test-model "$HOME_DIR/saved_models/multi_res_cnn_bilstm_Aug_05_11:32:20/model_best_prec_at_8.pth" \
  --dataset mimic4_icd9 \
  --gpu
