#!/bin/bash

# =================================================================
# A very simple script to submit 10 SLURM jobs in a loop.
# =================================================================

echo "Submitting 10 data creation jobs..."

# A simple 'for' loop that counts from 0 to 9
for i in {0..9}
do
  # Submit the 'create_dataset.sh' script and pass the
  # current loop number 'i' as an argument.
  echo "--> Submitting job for scenario $i"
  sbatch create_dataset.sh "$i"
done

echo "All 10 jobs have been submitted."
