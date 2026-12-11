#!/bin/bash
#SBATCH --job-name=finetune
#SBATCH --nodes=1
#SBATCH --ntasks=1          # nb cpu
#SBATCH --gres=gpu:1        # nb gpu
#SBATCH --time=0-20:00      # max runtime (D-HH:MM)
#SBATCH --mem-per-cpu=8G
#SBATCH --nodelist=gpu2
#SBATCH --output=scripts/outputs/output.txt
#SBATCH --error=scripts/outputs/error.txt

source .venv/bin/activate
python -m brainchimp.train --epochs 1 --out data/mindgrab_finetuned/00-smoketest
