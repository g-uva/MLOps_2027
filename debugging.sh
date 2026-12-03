# Check your login and its Slurm accounts
whoami
sacctmgr show associations where user="$(whoami)" format=User,Account,Partition

# Check available partitions
sinfo -s

# Test submission without launching a job
sbatch --test-only --account=gpuuva088 --partition=gpu_a100 \
  slurm_jobs/batch_inference_decoder.job

# Checking job progression
job_id="..."
squeue -j "$job_id"
tail -f "vllm_batch_decoding${job_id}.log"

# For the encoding when the time comes
job_id_encode="..."
tail -f "vllm_batch_encoding_${job_id_encode}.log"