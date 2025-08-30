"""
    Holds PyTorch models
"""
from gensim.models import KeyedVectors
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform
from torch.autograd import Variable

import numpy as np

from math import floor
import random
import sys
import time

from constants import *
from dataproc import extract_wvs

class BaseModel(nn.Module):

    def __init__(self, Y, embed_file, dicts, lmbda=0, dropout=0.5, gpu=True, embed_size=100):
        super(BaseModel, self).__init__()
        torch.manual_seed(1337)
        self.gpu = gpu
        self.Y = Y
        self.embed_size = embed_size
        self.embed_drop = nn.Dropout(p=dropout)
        self.lmbda = lmbda

        #make embedding layer
        if embed_file:
            print("loading pretrained embeddings...")
            W = torch.Tensor(extract_wvs.load_embeddings(embed_file))

            self.embed = nn.Embedding(W.size()[0], W.size()[1], padding_idx=0)
            self.embed.weight.data = W.clone()
        else:
            #add 2 to include UNK and PAD
            vocab_size = len(dicts['ind2w'])
            self.embed = nn.Embedding(vocab_size+2, embed_size, padding_idx=0)
            

    def _get_loss(self, yhat, target, diffs=None):
        #calculate the BCE
        loss = F.binary_cross_entropy_with_logits(yhat, target)

        #add description regularization loss if relevant
        if self.lmbda > 0 and diffs is not None:
            diff = torch.stack(diffs).mean()
            loss = loss + diff
        return loss

    def embed_descriptions(self, desc_data, gpu):
        #label description embedding via convolutional layer
        #number of labels is inconsistent across instances, so have to iterate over the batch
        b_batch = []
        for inst in desc_data:
            if len(inst) > 0:
                if gpu:
                    lt = Variable(torch.cuda.LongTensor(inst))
                else:
                    lt = Variable(torch.LongTensor(inst))
                d = self.desc_embedding(lt)
                d = d.transpose(1,2)
                d = self.label_conv(d)
                d = F.max_pool1d(F.tanh(d), kernel_size=d.size()[2])
                d = d.squeeze(2)
                b_inst = self.label_fc1(d)
                b_batch.append(b_inst)
            else:
                b_batch.append([])
        return b_batch

    def _compare_label_embeddings(self, target, b_batch, desc_data):
        #description regularization loss 
        #b is the embedding from description conv
        #iterate over batch because each instance has different # labels
        diffs = []
        for i,bi in enumerate(b_batch):
            ti = target[i]
            inds = torch.nonzero(ti.data).squeeze().cpu().numpy()

            zi = self.final.weight[inds,:]
            diff = (zi - bi).mul(zi - bi).mean()

            #multiply by number of labels to make sure overall mean is balanced with regard to number of labels
            diffs.append(self.lmbda*diff*bi.size()[0])
        return diffs

class ConvAttnPool(BaseModel):

    def __init__(self, Y, embed_file, kernel_size, num_filter_maps, lmbda, gpu, dicts, embed_size=100, dropout=0.5, code_emb=None):
        super(ConvAttnPool, self).__init__(Y, embed_file, dicts, lmbda, dropout=dropout, gpu=gpu, embed_size=embed_size)

        #initialize conv layer
        self.conv = nn.Conv1d(self.embed_size, num_filter_maps, kernel_size=kernel_size, padding=int(floor(kernel_size/2)))
        xavier_uniform(self.conv.weight)

        #context vectors for computing attention
        self.U = nn.Linear(num_filter_maps, Y)
        xavier_uniform(self.U.weight)

        #final layer: create a matrix to use for the L binary classifiers
        self.final = nn.Linear(num_filter_maps, Y)
        xavier_uniform(self.final.weight)

        #initialize with trained code embeddings if applicable
        if code_emb:
            self._code_emb_init(code_emb, dicts)
            #also set conv weights to do sum of inputs
            weights = torch.eye(self.embed_size).unsqueeze(2).expand(-1,-1,kernel_size)/kernel_size
            self.conv.weight.data = weights.clone()
            self.conv.bias.data.zero_()
        
        #conv for label descriptions
        #description module has its own embedding and convolution layers
        if lmbda > 0:
            W = self.embed.weight.data
            self.desc_embedding = nn.Embedding(W.size()[0], W.size()[1], padding_idx=0)
            self.desc_embedding.weight.data = W.clone()

            self.label_conv = nn.Conv1d(self.embed_size, num_filter_maps, kernel_size=kernel_size, padding=int(floor(kernel_size/2)))
            xavier_uniform(self.label_conv.weight)

            self.label_fc1 = nn.Linear(num_filter_maps, num_filter_maps)
            xavier_uniform(self.label_fc1.weight)

    def _code_emb_init(self, code_emb, dicts):
        code_embs = KeyedVectors.load_word2vec_format(code_emb)
        weights = np.zeros(self.final.weight.size())
        for i in range(self.Y):
            code = dicts['ind2c'][i]
            weights[i] = code_embs[code]
        self.U.weight.data = torch.Tensor(weights).clone()
        self.final.weight.data = torch.Tensor(weights).clone()
        
    def forward(self, x, target, desc_data=None, get_attention=True):
        #get embeddings and apply dropout
        x = self.embed(x)
        x = self.embed_drop(x)
        x = x.transpose(1, 2)

        #apply convolution and nonlinearity (tanh)
        x = F.tanh(self.conv(x).transpose(1,2))
        #apply attention
        alpha = F.softmax(self.U.weight.matmul(x.transpose(1,2)), dim=2)
        #document representations are weighted sums using the attention. Can compute all at once as a matmul
        m = alpha.matmul(x)
        #final layer classification
        y = self.final.weight.mul(m).sum(dim=2).add(self.final.bias)
        
        if desc_data is not None:
            #run descriptions through description module
            b_batch = self.embed_descriptions(desc_data, self.gpu)
            #get l2 similarity loss
            diffs = self._compare_label_embeddings(target, b_batch, desc_data)
        else:
            diffs = None
            
        #final sigmoid to get predictions
        yhat = y
        loss = self._get_loss(yhat, target, diffs)
        return yhat, loss, alpha


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=kernel_size//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = nn.Sequential()
        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch)
            )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.tanh(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = torch.tanh(out)
        return self.dropout(out)


class MultiResCNN(BaseModel):
    def __init__(self, Y, embed_file, dicts, kernel_sizes, conv_layers, num_filters, dropout=0.5, gpu=True, embed_size=100):
        super().__init__(Y, embed_file, dicts, dropout=dropout, gpu=gpu, embed_size=embed_size)

        # for each filter size build a small residual tower
        self.towers = nn.ModuleList()
        for k in kernel_sizes:
            modules = []
            # a simple conv to project embed_size to num_filters
            modules.append(nn.Conv1d(embed_size, num_filters, kernel_size=k, padding=k//2))
            xavier_uniform(modules[-1].weight)

            # residual blocks
            in_ch = num_filters
            for _ in range(conv_layers):
                modules.append(ResidualBlock(in_ch, num_filters, k, stride=1, dropout=dropout))
                in_ch = num_filters

            self.towers.append(nn.Sequential(*modules))

        # final attention + classification exactly as in CAML 
        self.U = nn.Linear(len(kernel_sizes)*num_filters, Y)
        xavier_uniform(self.U.weight)
        self.final = nn.Linear(len(kernel_sizes)*num_filters, Y)
        xavier_uniform(self.final.weight)

    def forward(self, x, target=None, desc_data=None, get_attention=False):
        x = self.embed(x)
        x = self.embed_drop(x)
        x = x.transpose(1, 2)

        # run each tower and collect their outputs
        tower_outs = []
        for tower in self.towers:
            h = torch.tanh(tower(x))
            h = h.transpose(1, 2)
            tower_outs.append(h)

        # concatenate along feature dim
        H = torch.cat(tower_outs, dim=2)

        # label‑wise attention
        # compute unnormalized scores
        scores = self.U.weight.unsqueeze(0).matmul(H.transpose(1,2))
        alpha = F.softmax(scores, dim=2)

        # get code‑specific doc representation
        m = alpha.matmul(H)            

        # final classification
        y = self.final.weight.unsqueeze(0).mul(m).sum(2) + self.final.bias.unsqueeze(0)

        # loss & return
        loss = self._get_loss(y, target) if target is not None else None
        return y, loss, alpha


class MultiResCNNBiLSTM(BaseModel):
    """
    MultiResCNN backbone followed by a Bi-LSTM and per-label attention.
    Combines multi-scale convolutional feature extraction with sequential modeling.
    """
    def __init__(self, Y, embed_file, dicts, kernel_sizes, conv_layers, num_filters, lstm_hidden, dropout=0.5, gpu=True, embed_size=100):
        super().__init__(Y, embed_file, dicts, dropout=dropout, gpu=gpu, embed_size=embed_size)
        # CNN towers
        self.towers = nn.ModuleList()
        for k in kernel_sizes:
            modules = []
            modules.append(nn.Conv1d(embed_size, num_filters,
                                     kernel_size=k, padding=k//2))
            xavier_uniform(modules[-1].weight)
            in_ch = num_filters
            for _ in range(conv_layers):
                modules.append(ResidualBlock(in_ch, num_filters, k, stride=1, dropout=dropout))
                in_ch = num_filters
            self.towers.append(nn.Sequential(*modules))
        # Bi-LSTM over CNN features
        self.bilstm = nn.LSTM(input_size=num_filters * len(kernel_sizes), hidden_size=lstm_hidden, num_layers=1, batch_first=True, bidirectional=True)
        # projection from 2*lstm_hidden to F_total
        F_total = num_filters * len(kernel_sizes)
        self.proj = nn.Linear(2 * lstm_hidden, F_total)
        xavier_uniform(self.proj.weight)

        # Attention and classification
        feat_dim = 2 * lstm_hidden
        self.U = nn.Linear(feat_dim, Y)
        xavier_uniform(self.U.weight)
        self.final = nn.Linear(F_total, Y)
        xavier_uniform(self.final.weight)

    def forward(self, x, target=None, desc_data=None, get_attention=False):
        B, L = x.size()
        emb = self.embed(x)
        emb = self.embed_drop(emb)
        cnn_in = emb.transpose(1, 2)
        # CNN towers
        tower_outs = []
        for tower in self.towers:
            h = torch.tanh(tower(cnn_in))
            h = h.transpose(1, 2)
            tower_outs.append(h)
        H_cnn = torch.cat(tower_outs, dim=2)
        # Bi-LSTM
        H_lstm, _ = self.bilstm(H_cnn)
        # project & fuse back to CNN feature space
        proj_out = self.proj(H_lstm)
        fused = H_cnn + proj_out
        # Per-label attention
        scores = self.U.weight.unsqueeze(0).matmul(H_lstm.transpose(1,2))
        alpha = F.softmax(scores, dim=2)
        m = alpha.matmul(fused)
        # Classification
        y = self.final.weight.unsqueeze(0).mul(m).sum(2) + self.final.bias.unsqueeze(0)
        loss = self._get_loss(y, target) if target is not None else None
        return y, loss, alpha
