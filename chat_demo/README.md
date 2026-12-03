# Snellius chat demo

Use Python 3.9 or newer and OpenSSH on your local machine. Use your existing SSH destination for Snellius, such as `snellius` if that is your configured alias. Confirm it can run commands without an interactive prompt with `ssh -T -o BatchMode=yes snellius 'command -v sbatch squeue sacct'`, substituting your destination. If your SSH setup uses an authenticated multiplexed connection, open it first.

From the root of your local checkout, run this command with your SSH destination, absolute Snellius checkout path, and assigned Slurm account and GPU partition. The account and partition shown are from `run_assignment.sh`.

```bash
python3 chat_demo/server.py \
  --ssh-host snellius \
  --remote-src /absolute/path/to/MLOps_2027/vllm/src \
  --account gpuuva088 \
  --partition gpu_a100
```

Open <http://127.0.0.1:8000>. The Snellius checkout must include the updated `slurm_jobs/batch_inference_decoder.job` and the existing decoder under `python_scripts/`. Its `vllm/src` directory must be writable and accessible from the login and compute nodes. The batch job uses the existing Apptainer container and Qwen3 model. Omitting `--account` uses your Slurm default account. Omitting `--partition` uses the batch job’s `gpu_course` directive.

Each submission saves `prompt.jsonl`, `response.jsonl`, and `slurm-<job-id>.log` under its own `vllm/src/data/chat-*` directory on Snellius. The page polls every five seconds while a job is active. Keep the backend running until the job finishes. If SSH drops during submission and the page reports an unknown outcome, check your Snellius jobs with `squeue --me` before restarting the backend. The job’s log path identifies its `data/chat-*` directory in `scontrol show job <job-id>`.
