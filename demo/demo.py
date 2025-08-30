#!/usr/bin/env python3
import torch
import argparse
import sys
import numpy as np
import csv
from collections import defaultdict

from constants import *
import datasets
import learn.tools as tools
import learn.models as models

def build_args():
    parser = argparse.ArgumentParser(description="Demo a single note through a trained model")
    parser.add_argument("--test-model", type=str, required=True, help="path to saved model (e.g. model_best_*.pth or checkpoint_latest.pth)")
    parser.add_argument("--vocab", type=str, required=True, help="vocab file used in training")
    parser.add_argument("--model", type=str, required=True, choices=[
        "conv_attn", "multi_res_cnn", "multi_res_cnn_bilstm", "saved"
    ], help="model architecture (must match the checkpoint)")
    parser.add_argument("--Y", type=str, required=True, help="label space (e.g. 'full' or size used in training)")
    parser.add_argument("--dataset", type=str, required=True, choices=['mimic4_icd9'], dest="version")
    parser.add_argument("--lmbda", type=float, default=0, help="description embedding lambda used in training")
    parser.add_argument("--embed-size", type=int, dest="embed_size", default=100, help="size of embedding dimension")
    parser.add_argument("--filter-size", type=str, default="10")
    parser.add_argument("--filter-sizes", type=str, default="3,5,7")
    parser.add_argument("--num-filter-maps", type=int, default=50)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--model-name", dest="model_name", type=str, default="", help="internal name for model (unused)")
    parser.add_argument("--code-emb", type=str, dest="code_emb", default=None)
    parser.add_argument("--public-model", dest="public_model", action="store_const", const=True, default=False)
    parser.add_argument("--gpu", dest="gpu", action="store_const", const=True, default=False)
    parser.add_argument("--text", type=str, required=True, help="the clinical note text to classify")
    parser.add_argument("--topk", type=int, default=10, help="how many top predictions to display")
    parser.add_argument("--conv-layers", type=int, dest="conv_layers", default=2)
    parser.add_argument("--lstm-hidden", type=int, dest="lstm_hidden", default=128)
    parser.add_argument("--rnn-dim", type=int, dest="rnn_dim", default=128)
    parser.add_argument("--cell-type", type=str, choices=["lstm", "gru"], default="gru")
    parser.add_argument("--rnn-layers", type=int, dest="rnn_layers", default=1)
    parser.add_argument("--bidirectional", dest="bidirectional", action="store_const", const=True, default=False)
    parser.add_argument("--data-path", type=str, required=True, help="path to train data")
    parser.add_argument("--codes-file", type=str, default=None, help="path to ground-truth codes file; use ';' or ',' as separators")

    args = parser.parse_args()

    # required positional-style attributes the training code expects
    args.model = args.model
    args.Y = args.Y
    args.version = args.version
    args.embed_file = None
    args.pool = None
    args.command = "demo"
    args.weight_decay = 0
    args.data_path = args.data_path
    return args

def make_input_array(text, w2ind, max_length):
    tokens = text.strip().split()
    oov_index = len(w2ind) + 1
    indexed = [int(w2ind[w]) if w in w2ind else oov_index for w in tokens]
    if len(indexed) > max_length:
        indexed = indexed[:max_length]
    length = max_length
    if len(indexed) < length:
        indexed.extend([0] * (length - len(indexed)))
    return np.array([indexed], dtype=np.int64)  # batch size 1

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def main():
    args = build_args()

    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")

    # load lookups with desc_embed depending on lambda
    desc_embed = args.lmbda > 0
    print("loading lookups...")
    dicts = datasets.load_lookups(args, desc_embed=desc_embed)

    ind2w = dicts['ind2w']
    w2ind = dicts['w2ind']
    ind2c = dicts['ind2c']
    c2ind = dicts['c2ind']

    # instantiate model and load checkpoint
    model = tools.pick_model(args, dicts)
    # if pick_model already loaded with test_model, it's done; otherwise:
    if not hasattr(model, 'eval'):
        raise RuntimeError("Model did not load correctly")
    model = model.to(device)
    model.eval()

    # prepare input
    from constants import MAX_LENGTH
    x = make_input_array(args.text, w2ind, MAX_LENGTH)
    x_tensor = torch.LongTensor(x).to(device)

    # no true target, supply dummy zero vector
    num_labels = len(ind2c)
    target = torch.zeros((1, num_labels), dtype=torch.float32).to(device)

    # handle description embedding: for demo we won't adapt unseen codes; pass None
    with torch.no_grad():
        yhat, loss, attn = model(x_tensor, target, desc_data=None, get_attention=False)
        # model outputs raw scores - apply sigmoid
        yhat = yhat.cpu().numpy()[0]
        probs = sigmoid(yhat)
    
    topk = args.topk
    sorted_inds = np.argsort(-probs)[:topk]
    pred_codes = [ind2c[i] for i in sorted_inds]

    # helper to normalize code strings
    def _norm(code: str) -> str:
        return code.strip()
    pred_codes_norm = [_norm(c) for c in pred_codes]

    # If ground truth file is supplied, read and compare
    gt_codes_norm = None
    if args.codes_file:
        with open(args.codes_file, "r", encoding="utf-8") as f:
            raw = f.read()
        # accept both ';' and ',' separators
        parts = raw.replace(",", ";").split(";")
        gt_codes_norm = [_norm(x) for x in parts if _norm(x)]
        gt_set = set(gt_codes_norm)
    else:
        gt_set = set()

    print(f"\nTop {topk} predictions:")

    # line-by-line output with correct/wrong when ground truth is available
    correct = 0
    for rank, (idx, code, code_norm) in enumerate(zip(sorted_inds, pred_codes, pred_codes_norm), 1):
        score = probs[idx]
        if gt_codes_norm is not None:
            is_hit = code_norm in gt_set
            mark = "correct" if is_hit else "wrong"
            if is_hit:
                correct += 1
            print(f"{rank:2d}. {code:8s}\t{score:.4f}  {mark}")
        else:
            print(f"{rank:2d}. {code:8s}\t{score:.4f}")
    
    # summary if we have ground truth
    if gt_codes_norm is not None:
        pred_set = set(pred_codes_norm)
        misses = [c for c in gt_codes_norm if c not in pred_set]   
        precision_at_k = correct / float(topk) if topk else 0.0
        recall_at_k = correct / float(len(gt_set)) if gt_set else 0.0

        print("\nSummary:")
        print(f"correct in top-{topk}: {correct}/{topk}  "
            f"(precision@{topk} = {precision_at_k:.3f}, recall@{topk} = {recall_at_k:.3f})")
        if misses:
            print("missed ground-truth codes:", ", ".join(misses))

if __name__ == "__main__":
    main()
