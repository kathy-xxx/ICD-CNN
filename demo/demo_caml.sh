#!/bin/bash

# configure
HOME_DIR="/Users/kathyx/Documents/研二下课程/6120/final_project/ICD-CNN"

MODEL_PATH="$HOME_DIR/saved_models/conv_attn_Jul_31_13:20:21/model_best_prec_at_8.pth"
MODEL_NAME="conv_attn"
TEXT_FILE="$HOME_DIR/demo/note.txt"  
CODES_FILE="$HOME_DIR/demo/codes.txt"
VOCAB="$HOME_DIR/mimicdata/mimic4_icd9/vocab.csv"
DATA_PATH="$HOME_DIR/mimicdata/mimic4_icd9/train_full.csv"
TOPK=10

export PYTHONPATH="$HOME_DIR:${PYTHONPATH:-}"

# read note
NOTE="$(cat "$TEXT_FILE")"

# run
python "$HOME_DIR/demo/demo.py" \
  --test-model "$MODEL_PATH" \
  --vocab "$VOCAB" \
  --model "$MODEL_NAME" \
  --Y full \
  --dataset mimic4_icd9 \
  --lmbda 0 \
  --filter-size 10 \
  --num-filter-maps 50 \
  --embed-size 100 \
  --dropout 0.2 \
  --text "$NOTE" \
  --topk "$TOPK" \
  --data-path "$DATA_PATH" \
  --codes-file "$CODES_FILE"
