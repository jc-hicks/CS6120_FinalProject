#!/bin/bash
# RQ1 batch job for the Explorer cluster: runs rq1_cluster_run.py (a pure Python script, no Jupyter).
#
#   cd /home/$USER/nlp_rq1            # holds rq1_cluster_run.py, this file, lexicon/, usable_words.csv, summary.csv
#   sbatch rq1_cluster.sbatch
#
# The job waits in the queue and starts on its own as soon as a GPU frees up. To wait for
# whichever GPU type frees up first, also submit with another type (the command line overrides
# the --gres line below), e.g.
#   sbatch --gres=gpu:a100:1 rq1_cluster.sbatch
# When one of them starts, it cancels its still-pending siblings (same job name), so only one runs.
# Needs a GPU with 20+ GB and bf16 support: h200, h100, a100 or l40s (not v100, t4 or p100).
# Every experiment saves per language and resumes, so if 8 hours is not enough just resubmit.

#SBATCH --job-name=rq1a100
#SBATCH --output=rq1_output_%j.txt
#SBATCH --error=rq1_error_%j.txt
#SBATCH --mail-user=YOUR_EMAIL@northeastern.edu   # put your email here
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --partition=gpu

set -u
cd "${SLURM_SUBMIT_DIR:-/home/$USER/nlp_rq1}"

# Only one copy should write results: cancel pending siblings submitted with other GPU types.
scancel --user="$USER" --name="$SLURM_JOB_NAME" --state=PENDING || true

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

module load anaconda3/2024.06

# HF_HOME is set inside the script too; set it here so pip/hub tools agree.
export HF_HOME="/scratch/$USER/hf_cache"
export PYTHONUNBUFFERED=1

# Gemma 4 needs a recent transformers; install into ~/.local only if the import fails.
python -c "import torch, transformers.models.gemma4, accelerate" 2>/dev/null || \
    python -m pip install --user -q -U transformers accelerate "numpy<2"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# Default: both models (gemma then qwen), all experiments incl. the early-layer readers.
# Options: --models gemma | --models qwen | --skip-early | --learned-lens
python -u rq1_cluster_run.py --models gemma qwen
status=$?
echo "done at $(date), exit code $status"
exit $status
