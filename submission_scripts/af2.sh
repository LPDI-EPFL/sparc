#!/bin/bash
#SBATCH --chdir /work/lpdi/users/hilditch/scripts/repos/swRHO_dev/sparc/output/00_logging
#SBATCH --job-name=msaf2
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 8
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --mem 32gb
#SBATCH --time 1:00:00
#SBATCH --output=msaf2_%j.log

set -euo pipefail

source /home/hilditch/miniconda3/etc/profile.d/conda.sh
set +u
conda activate Sparc
set -u

python /work/lpdi/users/hilditch/scripts/repos/swRHO_dev/sparc/utils/af2_from_multistate_mpnn.py \
        -input_dir /work/lpdi/users/hilditch/scripts/repos/swRHO_dev/sparc/output/03_multistate_mpnn/seqs/ \
        -output_dir /scratch/hilditch/de_novo_retinal_switches/output/04_af2/ \
        -logging_dir /work/lpdi/users/hilditch/scripts/repos/swRHO_dev/sparc/output/00_logging/ \
        -csv /work/lpdi/users/hilditch/scripts/repos/swRHO_dev/sparc/output/00_logging/04_multistate_mpnn_log.csv \
        -params /work/lpdi/users/hilditch/software/params
