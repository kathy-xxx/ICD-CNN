"""
    Use the vocabulary to load a matrix of pre-trained word vectors
"""
import csv
import os
import gensim.models
from tqdm import tqdm

from constants import *
import datasets

import numpy as np

def gensim_to_embeddings(wv_file, vocab_file, Y, outfile=None):
    model = gensim.models.Word2Vec.load(wv_file)
    wv = model.wv
    #free up memory
    del model

    vocab = set()
    with open(vocab_file, 'r') as vocabfile:
        for i,line in enumerate(vocabfile):
            line = line.strip()
            if line != '':
                vocab.add(line)
    ind2w = {i+1:w for i,w in enumerate(sorted(vocab))}

    W, words = build_matrix(ind2w, wv)

    if outfile is None:
        outfile = wv_file.replace('.w2v', '.embed')

    #smash that save button
    save_embeddings(W, words, outfile)

def build_matrix(ind2w, wv):
    """
        Go through vocab in order. Find vocab word in wv.index2word, then call wv.word_vec(wv.index2word[i]).
        Put results into one big matrix.
        Note: ind2w starts at 1 (saving 0 for the pad character), but gensim word vectors starts at 0
    """
    n_tokens = len(ind2w) + 1
    vector_size = wv.vectors.shape[1]
    W = np.zeros((n_tokens, vector_size), dtype=np.float32)
    words = [PAD_CHAR]
    for idx, word in tqdm(ind2w.items()):
        if idx >= n_tokens:
            break    
        try:
            W[idx] = wv.get_vector(word)
        except KeyError:
            pass
        words.append(word)
    return W, words

def save_embeddings(W, words, outfile):
    with open(outfile, 'w') as o:
        #pad token already included
        for i in range(len(words)):
            line = [words[i]]
            line.extend([str(d) for d in W[i]])
            o.write(" ".join(line) + "\n")

def load_embeddings(embed_file):
    #also normalizes the embeddings
    W = []
    with open(embed_file) as ef:
        for line in ef:
            line = line.rstrip().split()
            vec = np.array(line[1:]).astype(np.float32)
            vec = vec / float(np.linalg.norm(vec) + 1e-6)
            W.append(vec)
    #UNK embedding, gaussian randomly initialized 
    print("adding unk embedding")
    unk = np.random.randn(W[-1].shape[0]).astype(np.float32)
    unk /= (np.linalg.norm(unk) + 1e-6)
    W.append(unk)
    return np.vstack(W)

