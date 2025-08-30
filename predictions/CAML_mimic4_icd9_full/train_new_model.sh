#!/bin/bash

# Define home path here
HOME_DIR="$HOME/ICD-CNN"

# Make sure Python can import constants.py
export PYTHONPATH="$HOME_DIR:$PYTHONPATH"

# Invoke training.py
python "$HOME_DIR/learn/training.py" \
  "$HOME_DIR/mimicdata/mimic4_icd9/train_full.csv" \
  "$HOME_DIR/mimicdata/mimic4_icd9/vocab.csv" \
  full conv_attn 45 \
  --filter-size 10 \
  --num-filter-maps 50 \
  --dropout 0.2 \
  --patience 3 \
  --lr 0.0001 \
  --criterion prec_at_8 \
  --embed-file "$HOME_DIR/mimicdata/mimic4_icd9/processed_full.embed" \
  --dataset mimic4_icd9 \
  --gpu
