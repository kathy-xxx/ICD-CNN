"""
    Reads NOTEEVENTS file, finds the discharge summaries, preprocesses them and writes out the filtered dataset.
"""
import csv

from nltk.tokenize import RegexpTokenizer

from tqdm import tqdm

from constants import MIMIC_3_DIR, MIMIC_4_ICD9_DIR

#retain only alphanumeric
tokenizer = RegexpTokenizer(r'\w+')

def write_discharge_summaries(out_file, version='mimic3'):
    if version == 'mimic3':
        notes_file = '%s/NOTEEVENTS.csv' % (MIMIC_3_DIR)
        print("processing notes file")
        with open(notes_file, 'r') as csvfile:
            with open(out_file, 'w') as outfile:
                print("writing to %s" % (out_file))
                outfile.write(','.join(['SUBJECT_ID', 'HADM_ID', 'CHARTTIME', 'TEXT']) + '\n')
                notereader = csv.reader(csvfile)
                #header
                next(notereader)
                i = 0
                for line in tqdm(notereader):
                    subj = int(line[1])
                    category = line[6]
                    if category == "Discharge summary":
                        note = line[10]
                        #tokenize, lowercase and remove numerics
                        tokens = [t.lower() for t in tokenizer.tokenize(note) if not t.isnumeric()]
                        text = '"' + ' '.join(tokens) + '"'
                        outfile.write(','.join([line[1], line[2], line[4], text]) + '\n')
                    i += 1
        return out_file
    else:
        notes_file = '%s/discharge.csv' % (MIMIC_4_ICD9_DIR)
        print("processing notes file")
        with open(notes_file, 'r') as csvfile:
            with open(out_file, 'w') as outfile:
                print("writing to %s" % (out_file))
                outfile.write(','.join(['SUBJECT_ID', 'HADM_ID', 'CHARTTIME', 'TEXT']) + '\n')
                notereader = csv.reader(csvfile)
                #header
                next(notereader)
                i = 0
                for line in tqdm(notereader):
                    subj = int(line[1])
                    category = line[3]
                    if category == "DS":
                        note = line[7]
                        #tokenize, lowercase and remove numerics
                        tokens = [t.lower() for t in tokenizer.tokenize(note) if not t.isnumeric()]
                        text = '"' + ' '.join(tokens) + '"'
                        outfile.write(','.join([line[1], line[2], line[5], text]) + '\n')
                    i += 1
        return out_file
