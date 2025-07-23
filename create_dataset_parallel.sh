#!/bin/bash
#SBATCH --partition=study
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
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

echo "Starting job $SLURM_JOB_ID on $(hostname)"

# Example 1: Run the same script with different arguments
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=0 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=1 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=2 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=3 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=4 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=5 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=6 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=7 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=8 &
srun --exclusive -N1 -n1 python run_data_creation_parallel.py --scenario_id=9 &

wait  # wait for all background processes to finish

echo "All tasks finished"
