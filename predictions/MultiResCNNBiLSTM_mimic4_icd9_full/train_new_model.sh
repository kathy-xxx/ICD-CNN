#!/bin/bash

# Define home path here
HOME_DIR="$HOME/ICD-CNN"

# Make sure Python can import constants.py
export PYTHONPATH="$HOME_DIR:$PYTHONPATH"

# Invoke training.py
python "$HOME_DIR/learn/training.py" \
  "$HOME_DIR/mimicdata/mimic4_icd9/train_full.csv" \
  "$HOME_DIR/mimicdata/mimic4_icd9/vocab.csv" \
  full multi_res_cnn_bilstm 5 \
  --filter-sizes "3,5,9,15,19,25" \
  --conv-layers 1 \
  --num-filter-maps 100 \
  --embed-size 100 \
  --dropout 0.2 \
  --patience 2 \
  --lr 0.0001 \
  --criterion prec_at_8 \
  --lstm-hidden 128 \
  --embed-file "$HOME_DIR/mimicdata/mimic4_icd9/processed_full.embed" \
  --dataset mimic4_icd9 \
  --gpu
