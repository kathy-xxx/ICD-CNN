import os

# change to your home directory
HOME_DIR = '/Users/kathyx/Documents/研二下课程/6120/final_project/ICD-CNN/'

PAD_CHAR = "**PAD**"
EMBEDDING_SIZE = 100
MAX_LENGTH = 2500

# where you want to save any models you may train
MODEL_DIR = os.path.join(HOME_DIR, 'saved_models')

DATA_DIR = os.path.join(HOME_DIR, 'mimicdata')
MIMIC_4_ICD9_DIR = os.path.join(DATA_DIR, 'mimic4_icd9')
