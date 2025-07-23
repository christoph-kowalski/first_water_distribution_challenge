#!/bin/bash 
#SBATCH --partition=study
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=100:00:00

CUDA_DEVICE=$(echo "$CUDA_VISIBLE_DEVICES," | cut -d',' -f $((SLURM_LOCALID + 1)) );
T_REGEX='^[0-9]$';
if ! [[ "$CUDA_DEVICE" =~ $T_REGEX ]]; then
        echo "error no reserved gpu provided"
        exit 1;
fi
echo "Process $SLURM_PROCID of Job $SLURM_JOBID with the local id $SLURM_LOCALID using gpu id              +++$CUDA_DEVICE (we may use gpu: $CUDA_VISIBLE_DEVICES on $(hostname))"
echo "computing on $(nvidia-smi --query-gpu=gpu_name --format=csv -i $CUDA_DEVICE | tail -n 1)"

sleep 30
echo "done"

SCENARIO_ID="$1"
echo "$SCENARIO_ID"
# path to conda script
#source /homes/ckowalski/miniconda3/etc/profile.d/conda.sh

# activate environment
#conda activate WaterDistribution

# run script
python run_data_creation_parallel.py --scenario_id "$SCENARIO_ID"
