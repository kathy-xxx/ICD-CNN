#!/bin/bash
#
# SBATCH directives
#
#SBATCH --job-name=multirescnn_mimic4_icd9_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1           
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00           
#SBATCH --output=logs/multirescnn_mimic4_icd9_eval.%j.out
#SBATCH --error=logs/multirescnn_mimic4_icd9_eval.%j.err

# ---- environment setup ----
module purge
module load cuda/12.8.0          
# activate conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate icd-cnn-train 

# go to repo root
cd $HOME/ICD-CNN

srun bash ./predictions/MultiResCNN_mimic4_icd9_full/evaluate_model.sh
