#!/bin/bash
#
# SBATCH directives
#
#SBATCH --job-name=multirescnnbilstm_mimic4_icd9_full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --nodes=1                      
#SBATCH --ntasks=1                       
#SBATCH --cpus-per-task=4            
#SBATCH --mem=32G                        
#SBATCH --time=08:00:00                
#SBATCH --output=logs/multirescnnbilstm_mimic4_icd9_full.%j.out   
#SBATCH --error=logs/multirescnnbilstm_mimic4_icd9_full.%j.err   

# ---- your environment setup ----
module purge
module load cuda/12.8.0

# activate conda env
source "$(conda info --base)/etc/profile.d/conda.sh"  
conda activate icd-cnn-train      

cd $HOME/ICD-CNN

# ---- run training script ----
srun bash ./predictions/MultiResCNNBiLSTM_mimic4_icd9_full/train_new_model.sh
