"""
    Main training code. Loads data, builds the model, trains, tests, evaluates, writes outputs, etc.
"""
import torch
import torch.optim as optim
from torch.autograd import Variable
import torch.nn.functional as F

import csv
import argparse
import os 
import numpy as np
import operator
import random
import sys
import time
from tqdm import tqdm
from collections import defaultdict

from constants import *
import datasets
import evaluation
import interpret
import persistence
import learn.models as models
import learn.tools as tools

CHECKPOINT_NAME = "checkpoint_latest.pth"

def main(args):
    start = time.time()
    args, model, optimizer, params, dicts, resume_info, model_dir, device = init(args)
    epochs_trained = train_epochs(args, model, optimizer, params, dicts, resume_info, model_dir, device)
    print("TOTAL ELAPSED TIME FOR %s MODEL AND %d EPOCHS: %f" % (args.model, epochs_trained, time.time() - start))

def init(args):
    """
        Load data, build model, create optimizer, create vars to hold metrics, etc.
    """
    # mutual exclusion
    if args.test_model and args.resume:
        raise ValueError("Cannot specify both --test-model and --resume. Use --resume to continue training or --test-model for evaluation.")

    #need to handle really large text fields
    csv.field_size_limit(sys.maxsize)

    # device
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")

    #load vocab and other lookups
    desc_embed = args.lmbda > 0
    print("loading lookups...")
    dicts = datasets.load_lookups(args, desc_embed=desc_embed)

    model = tools.pick_model(args, dicts)
    model = model.to(device)
    print(model)

    if not args.test_model:
        optimizer = optim.Adam(model.parameters(), weight_decay=args.weight_decay, lr=args.lr)
    else:
        optimizer = None

    params = tools.make_param_dict(args)

    # Determine model_dir and resume_path
    if args.test_model:
        model_dir = os.path.dirname(os.path.abspath(args.test_model))
        resume_path = args.test_model  # load for eval, no resume checkpointing
    elif args.resume:
        # resume training from provided checkpoint
        resume_path = args.resume
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Resume checkpoint {resume_path} does not exist.")
        model_dir = os.path.dirname(os.path.abspath(resume_path))
    else:
        # fresh training run
        model_dir = os.path.join(MODEL_DIR, '_'.join([args.model, time.strftime('%b_%d_%H:%M:%S', time.localtime())]))
        os.makedirs(model_dir, exist_ok=True)
        resume_path = os.path.join(model_dir, CHECKPOINT_NAME)

    resume_info = {'start_epoch': 0}

    if os.path.exists(resume_path) and not args.test_model:
        print(f"Resuming from checkpoint {resume_path}")
        ckpt = torch.load(resume_path)
        resume_info['start_epoch'] = ckpt.get('epoch', 0)
        # restore model/optimizer
        model.load_state_dict(ckpt['model_state'])
        model = model.to(device)
        if optimizer is not None and 'optim_state' in ckpt and ckpt['optim_state'] is not None:
            optimizer.load_state_dict(ckpt['optim_state'])
        # restore RNGs
        if 'torch_rng' in ckpt:
            torch.set_rng_state(ckpt['torch_rng'])
        if torch.cuda.is_available() and 'cuda_rng' in ckpt and ckpt['cuda_rng']:
            torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
        if 'py_random' in ckpt:
            random.setstate(ckpt['py_random'])
        if 'np_random' in ckpt:
            np.random.set_state(ckpt['np_random'])
        print(f"Resumed at epoch {resume_info['start_epoch']}")
    
    return args, model, optimizer, params, dicts, resume_info, model_dir, device

def train_epochs(args, model, optimizer, params, dicts, resume_info, model_dir, device):
    """
        Main loop. does train and test
    """
    metrics_hist = defaultdict(lambda: [])
    metrics_hist_te = defaultdict(lambda: [])
    metrics_hist_tr = defaultdict(lambda: [])

    test_only = args.test_model is not None
    evaluate = args.test_model is not None

    start_epoch = resume_info.get('start_epoch', 0)

    #train for n_epochs unless criterion metric does not improve for [patience] epochs
    for epoch in range(start_epoch, args.n_epochs):
        if epoch == 0 and not args.test_model and start_epoch == 0:
            # first new run already has model_dir created in init
            pass
        
        metrics_all = one_epoch(model, optimizer, args.Y, epoch, args.n_epochs, args.batch_size, args.data_path,
                                                  args.version, test_only, dicts, model_dir, 
                                                  args.samples, device, args.quiet)

        for name in metrics_all[0].keys():
            metrics_hist[name].append(metrics_all[0][name])
        for name in metrics_all[1].keys():
            metrics_hist_te[name].append(metrics_all[1][name])
        for name in metrics_all[2].keys():
            metrics_hist_tr[name].append(metrics_all[2][name])
        metrics_hist_all = (metrics_hist, metrics_hist_te, metrics_hist_tr)

        # save metrics, model, params
        persistence.save_everything(args, metrics_hist_all, model, model_dir, params, args.criterion, evaluate)

        # checkpoint at end of epoch
        if not args.test_model:
            save_checkpoint(model_dir, model, optimizer, epoch + 1)  # store next epoch to run

        if test_only:
            break

        if args.criterion in metrics_hist and early_stop(metrics_hist, args.criterion, args.patience):
            #stop training, do tests on test and train sets, and then stop the script
            print("%s hasn't improved in %d epochs, early stopping..." % (args.criterion, args.patience))
            test_only = True
            args.test_model = '%s/model_best_%s.pth' % (model_dir, args.criterion)
            model = tools.pick_model(args, dicts).to(device)
    return epoch+1

def save_checkpoint(model_dir, model, optimizer, epoch):
    ckpt = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optim_state': optimizer.state_dict() if optimizer is not None else None,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.is_available() and torch.cuda.get_rng_state_all(),
        'py_random': random.getstate(),
        'np_random': np.random.get_state(),
    }
    torch.save(ckpt, os.path.join(model_dir, CHECKPOINT_NAME))

def early_stop(metrics_hist, criterion, patience):
    if not np.all(np.isnan(metrics_hist[criterion])):
        if len(metrics_hist[criterion]) >= patience:
            if criterion == 'loss_dev': 
                return np.nanargmin(metrics_hist[criterion]) < len(metrics_hist[criterion]) - patience
            else:
                return np.nanargmax(metrics_hist[criterion]) < len(metrics_hist[criterion]) - patience
    else:
        #keep training if criterion results have all been nan so far
        return False
        
def one_epoch(model, optimizer, Y, epoch, n_epochs, batch_size, data_path, version, testing, dicts, model_dir, 
              samples, device, quiet):
    """
        Wrapper to do a training epoch and test on dev
    """
    if not testing:
        losses, unseen_code_inds = train(model, optimizer, Y, epoch, batch_size, data_path, device, version, dicts, quiet)
        loss = np.mean(losses)
        print("epoch loss: " + str(loss))
    else:
        loss = np.nan
        if model.lmbda > 0:
            #still need to get unseen code inds
            print("getting set of codes not in training set")
            c2ind = dicts['c2ind']
            unseen_code_inds = set(dicts['ind2c'].keys())
            num_labels = len(dicts['ind2c'])
            with open(data_path, 'r') as f:
                r = csv.reader(f)
                #header
                next(r)
                for row in r:
                    unseen_code_inds = unseen_code_inds.difference(set([c2ind[c] for c in row[3].split(';') if c != '']))
            print("num codes not in train set: %d" % len(unseen_code_inds))
        else:
            unseen_code_inds = set()

    fold = 'test' if version == 'mimic2' else 'dev'
    if epoch == n_epochs - 1:
        print("last epoch: testing on test and train sets")
        testing = True
        quiet = False

    #test on dev
    metrics = test(model, Y, epoch, data_path, fold, device, version, unseen_code_inds, dicts, samples, model_dir,
                   testing)
    if testing or epoch == n_epochs - 1:
        print("\nevaluating on test")
        metrics_te = test(model, Y, epoch, data_path, "test", device, version, unseen_code_inds, dicts, samples, 
                          model_dir, True)
    else:
        metrics_te = defaultdict(float)
        fpr_te = defaultdict(lambda: [])
        tpr_te = defaultdict(lambda: [])
    metrics_tr = {'loss': loss}
    metrics_all = (metrics, metrics_te, metrics_tr)
    return metrics_all


def train(model, optimizer, Y, epoch, batch_size, data_path, device, version, dicts, quiet):
    """
        Training loop.
        output: losses for each example for this iteration
    """
    print("EPOCH %d" % epoch)
    num_labels = len(dicts['ind2c'])

    losses = []
    #how often to print some info to stdout
    # print_every = 25
    print_every = 1000

    ind2w, w2ind, ind2c, c2ind = dicts['ind2w'], dicts['w2ind'], dicts['ind2c'], dicts['c2ind']
    unseen_code_inds = set(ind2c.keys())
    desc_embed = model.lmbda > 0

    model.train()
    gen = datasets.data_generator(data_path, dicts, batch_size, num_labels, version=version, desc_embed=desc_embed)
    for batch_idx, tup in tqdm(enumerate(gen)):
        data, target, _, code_set, descs = tup
        data = torch.LongTensor(data).to(device)
        target = torch.FloatTensor(target).to(device)
        unseen_code_inds = unseen_code_inds.difference(code_set)

        optimizer.zero_grad()

        if desc_embed:
            desc_data = descs
        else:
            desc_data = None

        output, loss, _ = model(data, target, desc_data=desc_data)

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if not quiet and batch_idx % print_every == 0:
            #print the average loss of the last 10 batches
            print("Train epoch: {} [batch #{}, batch_size {}, seq length {}]\tLoss: {:.6f}".format(
                epoch, batch_idx, data.size()[0], data.size()[1], np.mean(losses[-10:])))
    return losses, unseen_code_inds

def unseen_code_vecs(model, code_inds, dicts, device):
    """
        Use description module for codes not seen in training set.
    """
    code_vecs = tools.build_code_vecs(code_inds, dicts)
    code_inds, vecs = code_vecs
    #wrap it in an array so it's 3d
    desc_embeddings = model.embed_descriptions([vecs], device=device)[0]
    desc_embeddings = desc_embeddings.to(model.final.weight.device)
    #replace relevant final_layer weights with desc embeddings 
    model.final.weight.data[code_inds, :] = desc_embeddings.data
    model.final.bias.data[code_inds] = 0

def test(model, Y, epoch, data_path, fold, device, version, code_inds, dicts, samples, model_dir, testing):
    """
        Testing loop.
        Returns metrics
    """
    filename = data_path.replace('train', fold)
    print('file for evaluation: %s' % filename)
    num_labels = len(dicts['ind2c'])

    #initialize stuff for saving attention samples
    if samples:
        tp_file = open('%s/tp_%s_examples_%d.txt' % (model_dir, fold, epoch), 'w')
        fp_file = open('%s/fp_%s_examples_%d.txt' % (model_dir, fold, epoch), 'w')
        window_size = getattr(model, "conv", None)
        window_size = window_size.weight.data.size()[2] if window_size is not None else None

    y, yhat, yhat_raw, hids, losses = [], [], [], [], []
    ind2w, w2ind, ind2c, c2ind = dicts['ind2w'], dicts['w2ind'], dicts['ind2c'], dicts['c2ind']

    desc_embed = model.lmbda > 0
    if desc_embed and len(code_inds) > 0:
        unseen_code_vecs(model, code_inds, dicts, device)

    model.eval()
    gen = datasets.data_generator(filename, dicts, 1, num_labels, version=version, desc_embed=desc_embed)
    with torch.no_grad():
        for batch_idx, tup in tqdm(enumerate(gen)):
            data, target, hadm_ids, _, descs = tup
            data = torch.LongTensor(data).to(device)
            target = torch.FloatTensor(target).to(device)

            desc_data = descs if desc_embed else None

            get_attn = samples and (np.random.rand() < 0.02 or (fold == 'test' and testing))
            output, loss, alpha = model(data, target, desc_data=desc_data, get_attention=get_attn)

            output = torch.sigmoid(output)
            output_np = output.cpu().numpy()
            losses.append(loss.item())
            target_data = target.cpu().numpy()
            if get_attn and samples:
                interpret.save_samples(data, output_np, target_data, alpha, window_size, epoch, tp_file, fp_file, dicts=dicts)

            yhat_raw.append(output_np)
            yhat.append(np.round(output_np))
            y.append(target_data)
            hids.extend(hadm_ids)

    #close files if needed
    if samples:
        tp_file.close()
        fp_file.close()

    y = np.concatenate(y, axis=0)
    yhat = np.concatenate(yhat, axis=0)
    yhat_raw = np.concatenate(yhat_raw, axis=0)

    #write the predictions
    preds_file = persistence.write_preds(yhat, model_dir, hids, fold, ind2c, yhat_raw)
    #get metrics
    k = 5 if num_labels == 50 else [8,15]
    metrics = evaluation.all_metrics(yhat, y, k=k, yhat_raw=yhat_raw)
    evaluation.print_metrics(metrics)
    metrics['loss_%s' % fold] = np.mean(losses)
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train a neural network on some clinical documents")
    parser.add_argument("data_path", type=str,
                        help="path to a file containing sorted train data. dev/test splits assumed to have same name format with 'train' replaced by 'dev' and 'test'")
    parser.add_argument("vocab", type=str, help="path to a file holding vocab word list for discretizing words")
    parser.add_argument("Y", type=str, help="size of label space")
    parser.add_argument("model", type=str, choices=["conv_attn", "multi_res_cnn", "multi_res_cnn_bilstm", "conv_attn_bilstm", "saved"], help="model")
    parser.add_argument("n_epochs", type=int, help="number of epochs to train")
    parser.add_argument("--embed-file", type=str, required=False, dest="embed_file",
                        help="path to a file holding pre-trained embeddings")
    parser.add_argument("--cell-type", type=str, choices=["lstm", "gru"], help="what kind of RNN to use (default: GRU)", dest='cell_type',
                        default='gru')
    parser.add_argument("--rnn-dim", type=int, required=False, dest="rnn_dim", default=128,
                        help="size of rnn hidden layer (default: 128)")
    parser.add_argument("--bidirectional", dest="bidirectional", action="store_const", required=False, const=True,
                        help="optional flag for rnn to use a bidirectional model")
    parser.add_argument("--rnn-layers", type=int, required=False, dest="rnn_layers", default=1,
                        help="number of layers for RNN models (default: 1)")
    parser.add_argument("--embed-size", type=int, required=False, dest="embed_size", default=100,
                        help="size of embedding dimension. (default: 100)")
    parser.add_argument("--filter-size", type=str, required=False, dest="filter_size", default=4,
                        help="size of convolution filter to use. (default: 3) For multi_conv_attn, give comma separated integers, e.g. 3,4,5")
    parser.add_argument("--num-filter-maps", type=int, required=False, dest="num_filter_maps", default=50,
                        help="size of conv output (default: 50)")
    parser.add_argument("--pool", choices=['max', 'avg'], required=False, dest="pool", help="which type of pooling to do (logreg model only)")
    parser.add_argument("--code-emb", type=str, required=False, dest="code_emb", 
                        help="point to code embeddings to use for parameter initialization, if applicable")
    parser.add_argument("--weight-decay", type=float, required=False, dest="weight_decay", default=0,
                        help="coefficient for penalizing l2 norm of model weights (default: 0)")
    parser.add_argument("--lr", type=float, required=False, dest="lr", default=1e-3,
                        help="learning rate for Adam optimizer (default=1e-3)")
    parser.add_argument("--batch-size", type=int, required=False, dest="batch_size", default=16,
                        help="size of training batches")
    parser.add_argument("--dropout", dest="dropout", type=float, required=False, default=0.5,
                        help="optional specification of dropout (default: 0.5)")
    parser.add_argument("--lmbda", type=float, required=False, dest="lmbda", default=0,
                        help="hyperparameter to tradeoff BCE loss and similarity embedding loss. defaults to 0, which won't create/use the description embedding module at all. ")
    parser.add_argument("--dataset", type=str, choices=['mimic2', 'mimic3', 'mimic4_icd9', 'mimic4_icd10'], dest="version", default='mimic3', required=False,
                        help="version of MIMIC in use (default: mimic3)")
    parser.add_argument("--test-model", type=str, dest="test_model", required=False, help="path to a saved model to load and evaluate")
    parser.add_argument("--criterion", type=str, default='f1_micro', required=False, dest="criterion",
                        help="which metric to use for early stopping (default: f1_micro)")
    parser.add_argument("--patience", type=int, default=3, required=False,
                        help="how many epochs to wait for improved criterion metric before early stopping (default: 3)")
    parser.add_argument("--gpu", dest="gpu", action="store_const", required=False, const=True,
                        help="optional flag to use GPU if available")
    parser.add_argument("--public-model", dest="public_model", action="store_const", required=False, const=True,
                        help="optional flag for testing pre-trained models from the public github")
    parser.add_argument("--stack-filters", dest="stack_filters", action="store_const", required=False, const=True,
                        help="optional flag for multi_conv_attn to instead use concatenated filter outputs, rather than pooling over them")
    parser.add_argument("--samples", dest="samples", action="store_const", required=False, const=True,
                        help="optional flag to save samples of good / bad predictions")
    parser.add_argument("--quiet", dest="quiet", action="store_const", required=False, const=True,
                        help="optional flag not to print so much during training")
    parser.add_argument("--filter-sizes", type=str, dest="filter_sizes", default="3,5,7", required=False,
                        help="Comma-separated list of kernel sizes for MultiResCNN (e.g. '3,5,7')")
    parser.add_argument("--conv-layers", type=int, dest="conv_layers", default=2, required=False,
                        help="Number of residual blocks per filter size for MultiResCNN (default: 2)")
    parser.add_argument("--lstm-hidden", type=int, dest="lstm_hidden", default=128,
                        help="hidden size of BiLSTM layer for multirescnn_bilstm model")
    parser.add_argument("--resume", type=str, dest="resume", required=False,
                        help="path to a checkpoint_latest.pth to resume training from")
    args = parser.parse_args()
    command = ' '.join(['python'] + sys.argv)
    args.command = command
    main(args)

