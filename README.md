# ICD-9 Code Prediction (CNN)

This repo predicts ICD-9 codes from clinical text using CNN-based models.
It builds on the CAML codebase: [jamesmullenbach/caml-mimic](https://github.com/jamesmullenbach/caml-mimic).

## Environments
### Demo (CPU, macOS)
first, create a new conda environment with the provided `icd-cnn-demo.yml` by running
```
conda env create -f icd-cnn-demo.yml
```

next, activate the conda environment by running
```
conda activate icd-cnn-demo
```

### Training / Evaluation (GPU, Linux)
first, create a new conda environment with the provided `icd-cnn-train.yml` by running
```
conda env create -f icd-cnn-train.yml
```

next, activate the conda environment by running:
```
conda activate icd-cnn-train
```

## Data

For processing data from scratch:

1. Edit constants.py and set your paths (e.g., HOME_DIR, DATA_DIR, etc.).

2. Put MIMIC-IV files in this layout:
    ```
    mimicdata
    |   ICD9_descriptions (already in repo)
    └───mimic4_icd9/
    |   |   discharge.csv
    |   |   diagnoses_icd.csv
    |   |   procedures_icd.csv
    |   |   *_hadm_ids.csv (already in repo)
    ```
    The MIMIC-IV files can be obtained from [this repository](https://physionet.org/content/mimiciv/3.1/).
    
 3. Run all cells in `notebooks/dataproc_mimic_IV_icd9.ipynb`.

## Demo
1. Make sure the demo env is active:

    ```
    conda activate icd-cnn-demo
    ```

2. Go to the demo folder:
    ```
    cd demo
    ```

3. (Optional) Edit:

    `note.txt` — the input note text

    `codes.txt` — ground-truth ICD-9 codes (use ; or , as separators)

    or you can go with default inputs

4. Set the project path (`HOME_DIR`)

    Edit each demo script (`demo_caml.sh`, `demo_multirescnn.sh`, `demo_multirescnnbilstm.sh`) and set:
    ```
    HOME_DIR="/absolute/path/to/ICD-CNN"
    ```

5. Make demo scripts executable:
    ```
    chmod +x demo_caml.sh demo_multirescnn.sh demo_multirescnnbilstm.sh
    ```

6. Run a demo:

    to test over `caml` model, run
    ```
    ./demo_caml.sh
    ```

    to test over `multirescnn` model, run
    ```
    ./demo_multirescnn.sh
    ```

    to test over `multirescnn-bilstm` model, run
    ```
    ./demo_multirescnnbilstm.sh
    ```

    You should see output like this:

    ```
    Top 10 predictions:
    1. 584.9       0.9823  correct
    2. 496         0.8554  wrong
    3. 272.4       0.7687  wrong
    4. 486         0.7528  correct
    5. V12.51      0.6576  correct
    6. 555.9       0.5287  correct
    7. 266.2       0.4437  correct
    8. 555.2       0.4295  wrong
    9. 787.91      0.3775  correct
    10. 276.51      0.2834  correct
    ```

    Change how many predictions you show by editing `TOPK` in the demo scripts.

## Saved models
We include pre-trained checkpoints for `CAML`, `MultiResCNN`, and `MultiResCNN-BiLSTM` under `saved_models/` folder.
Each model directory contains `model_best_prec_at_8.pth`.

To evaluate locally with GPU, use the scripts (`evaluate_model.sh`) under each model’s `predictions/` folder.

On an HPC with Slurm:
```
sbatch evaluate.sbatch

```

## Training a new model

Use the training env:
```
conda activate icd-cnn-train
```
Example scripts (`train_new_model.sh`) live under `predictions/` folder.

On an HPC with Slurm:
```
sbatch train.sbatch
```

## Model predictions

The predictions that provide the results in the paper are provided in `saved_models/`

- `preds_test.psv`: pipe-separated file with `HADM_ID `and predicted labels for the test set.


## Navigate through the codes
### Project Structure
```
ICD-CNN/
├─ README.md
├─ constants.py
├─ datasets.py
├─ evaluation.py
├─ persistence.py
├─ icd-cnn-demo.yml
├─ icd-cnn-train.yml
├─ demo/
│  ├─ demo.py
│  ├─ demo_caml.sh
│  ├─ demo_multirescnn.sh
│  ├─ demo_multirescnnbilstm.sh
│  ├─ note.txt
│  └─ codes.txt
├─ learn/
│  ├─ models.py
│  ├─ tools.py
│  ├─ interpret.py
│  └─ training.py
├─ logs/
├─ dataproc/
│  ├─ build_vocab.py
│  ├─ concat_and_split.py
│  ├─ extract_wvs.py
│  ├─ get_discharge_summaries.py
│  ├─ vocab_index_descriptions.py
│  └─ word_embeddings.py
├─ mimicdata/
│  ├─ mimid4icd9/
│  └─ ICD9_descriptions
├─ notebooks/
│  └─ dataproc_mimic_IV_icd9.ipynb
├─ predictions/
│  ├─ CAML_mimic4_icd9_full/
│  ├─ MultiResCNN_mimic4_icd9_full/
│  └─ MultiResCNNBiLSTM_mimic4_icd9_full/
└─ saved_models/

```

### data process
The entry point for data processing is `dataproc_mimic_IV_icd9.ipynb` under the file path `./notebooks`. This notebook transforms raw MIMIC-IV clinical data into a format suitable for training and pretrains embeddings, using functions written in `./dataproc`. Here are key steps:

1. ICD Code Processing

    Combine `diagnoses_icd.csv` and `procedures_icd.csv`, reformat ICD codes by adding periods back, and filter to ICD-9 codes only.

2. Clinical Text Processing

    Extract discharge summaries from `discharge.csv`. Tokenize and preprocess the text and filter to admissions with both notes and codes by calling `get_discharge_summaries.write_discharge_summaries()`.

3. Data Integration

    Merge clinical text with ICD codes by HADM_ID by calling `concat_and_split.concat_data()`. This step produces `notes_labeled.csv`.

4. Dataset Splitting

    Create train/dev/test splits by calling `concat_and_split.split_data()`. Then sort by document length for efficient batching during training.

5. Vocabulary Building

    Build vocabulary from training data only by calling `build_vocab.build_vocab()`. This creates `vocab.csv` with word-to-index mappings.

6. Word Embeddings

    Pre-train Word2Vec embeddings on all clinical text calling `word_embeddings.word_embeddings()`, producing `processed_full.w2v`. Then create embeddings for medical vocabulary by calling `extract_wvs.gensim_to_embeddings()` and save as `processed_full.embed` for model initialization.

7. ICD Code Descriptions

    Process ICD code descriptions using the built vocabulary by calling `vocab_index_descriptions()` function from `vocab_index_descriptions.py`, creating description vectors for regularization during training. This produces `description_vectors.vocab`.

### training
All functions related to training are those under `./learn`. `datasets.py` loads the data, `evaluation.py` provides multi-label metrics, and `persistence.py` saves the models. `training.py` is the central training script that orchestrates the entire model training process.

Here is the training flow:

1. `training.py` calls `tools.pick_model()` to instantiate the appropriate model architecture

2. `training.py` loads data using `datasets.py` functions

3. During training, `models.py` defines the forward pass and loss computation

4. `evaluation.py` is called during evaluation to compute comprehensive metrics (all_metrics(), print_metrics())

5. `interpret.py` is called during evaluation to save attention samples

6. `persistence.py` handles saving models, metrics, and predictions

#### Supporting Files in `./learn/`
- `models.py` 
    
    Neural Network Architectures
    
    - `BaseModel`: Abstract base class with common functionality
    
    - `ConvAttnPool`: CAML model with attention mechanism

    - `ResidualBlock`: Building block for residual networks
    
    - `MultiResCNN`: Multi-resolution CNN with residual connections

    - `MultiResCNNBiLSTM`: Combines MultiResCNN with BiLSTM

- `tools.py`
    
    Utility Functions
        
    - `pick_model()`: Factory function that creates the appropriate model based on arguments

    - `make_param_dict()`: Creates parameter dictionary for saving experiment metadata

    - `build_code_vecs()`: Builds description vectors for unseen ICD codes

- `interpret.py`

    Model Interpretability

    - `save_samples()`: Saves attention samples for model interpretability
    
    - `important_spans()`: Extracts important text spans that influenced predictions
    
    - `make_windows()`: Creates non-overlapping windows from attention scores