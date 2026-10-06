#!/bin/bash
#SBATCH --chdir /work/lpdi/users/hilditch/scripts/repos/swRHO_dev/sparc/output/00_logging
#SBATCH --job-name=msmpnn
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 8
#SBATCH --array=1-1
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --mem 32gb
#SBATCH --time 1:00:00
#SBATCH --output=msmpnn_%A_%a.log

set -euo pipefail

source /home/hilditch/miniconda3/etc/profile.d/conda.sh
set +u
conda activate Sparc
set -u

TASK_FILE='/work/lpdi/users/hilditch/scripts/repos/swRHO_dev/sparc/submission_scripts/multistate_mpnn.tasks'
GROUP_SIZE=1

FIRST=$(( (SLURM_ARRAY_TASK_ID - 1) * GROUP_SIZE + 1 ))
LAST=$(( SLURM_ARRAY_TASK_ID * GROUP_SIZE ))
sed -n "${FIRST},${LAST}p" "$TASK_FILE" | bash -ex
