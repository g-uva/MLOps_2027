# Creating the python env 1.1
python -m pip install uv # installs system-wide uv package

uv init --bare
uv add numpy torch pandas scikit-learn matplotlib
# With the env active
python -m pip install -e .


# After creating an env, run the data set splits 1.2
python tcga_data/make_splits.py

# Now we clean up the prompts using our decoder
cd vllm/src
sbatch --account=gpuuva088 --partition=gpu_a100 slurm_jobs/batch_inference_decoder.job
# It points to prompts_decoder.jsonl

# Run the encoder with the cleaned data
job_id="..." # from the `vllm/src/data/results_{job_id}.jsonl`
jq -c 'select(.report != null) | {pid, report: (.report | sub("^\\s*<think>\\s*</think>\\s*"; ""))}' \
  "data/results_${job_id}.jsonl" > data/cleaned_${job_id}_reports.jsonl

# Add it to the encoder
# NOTE -> it is hardcoded now, but please beware that this changes depending on the job :)

# Run the encoder
sbatch --account=gpuuva088 --partition=gpu_a100 slurm_jobs/batch_inference_encoder.job

# Then load the embeddings into the data loader:
# Go the root! :) PLEASE; and also inside the .venv obviously
python tcga_data/tcga_dataloader.py --text-embeddings="./vllm/src/data/embeddings.pkl"