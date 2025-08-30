"""
    Various utility methods
"""
import csv
import json
import math
import os
import pickle

import torch
from torch.autograd import Variable

from learn import models
from constants import *
import datasets
import persistence
import numpy as np

def pick_model(args, dicts):
    """
        Use args to initialize the appropriate model
    """
    Y = len(dicts['ind2c'])
    if args.model == "conv_attn":
        filter_size = int(args.filter_size)
        model = models.ConvAttnPool(Y, args.embed_file, filter_size, args.num_filter_maps, args.lmbda, args.gpu, dicts,
                                    embed_size=args.embed_size, dropout=args.dropout, code_emb=args.code_emb)
    elif args.model == "multi_res_cnn":
        ks = [int(k) for k in args.filter_sizes.split(',')]
        model = models.MultiResCNN(Y, args.embed_file, dicts, ks, args.conv_layers, args.num_filter_maps, args.dropout, args.gpu, args.embed_size)
    elif args.model == "conv_attn_bilstm":
        model = models.ConvAttnPoolBiLSTM(
            Y=Y,
            embed_file=args.embed_file,
            kernel_size=int(args.filter_size),
            num_filter_maps=args.num_filter_maps,
            lstm_hidden=args.lstm_hidden,
            lmbda=args.lmbda,
            gpu=args.gpu,
            dicts=dicts,
            embed_size=args.embed_size,
            dropout=args.dropout,
            code_emb=args.code_emb,
        )
    elif args.model == "multi_res_cnn_bilstm":
        ks = [int(k) for k in args.filter_sizes.split(',')]
        model = models.MultiResCNNBiLSTM(Y, args.embed_file, dicts, ks, args.conv_layers, args.num_filter_maps, args.lstm_hidden, args.dropout, args.gpu, args.embed_size)
    if args.test_model:
        sd = torch.load(args.test_model)
        model.load_state_dict(sd)
    if args.gpu:
        model.cuda()
    return model

def make_param_dict(args):
    """
        Make a list of parameters to save for future reference
    """
    param_vals = [args.Y, args.filter_size, args.dropout, args.num_filter_maps, args.rnn_dim, args.cell_type, args.rnn_layers, 
                  args.lmbda, args.command, args.weight_decay, args.version, args.data_path, args.vocab, args.embed_file, args.lr, args.filter_sizes, args.conv_layers]
    param_names = ["Y", "filter_size", "dropout", "num_filter_maps", "rnn_dim", "cell_type", "rnn_layers", "lmbda", "command",
                   "weight_decay", "version", "data_path", "vocab", "embed_file", "lr", "filter_sizes", "conv_layers"]
    params = {name:val for name, val in zip(param_names, param_vals) if val is not None}
    return params

def build_code_vecs(code_inds, dicts):
    """
        Get vocab-indexed arrays representing words in descriptions of each *unseen* label
    """
    code_inds = list(code_inds)
    ind2w, ind2c, dv_dict = dicts['ind2w'], dicts['ind2c'], dicts['dv']
    vecs = []
    for c in code_inds:
        code = ind2c[c]
        if code in dv_dict.keys():
            vecs.append(dv_dict[code])
        else:
            #vec is a single UNK if not in lookup
            vecs.append([len(ind2w) + 1])
    #pad everything
    vecs = datasets.pad_desc_vecs(vecs)
    return (torch.cuda.LongTensor(code_inds), vecs)

