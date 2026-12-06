# Snellius chat demo

## From a Snellius terminal

From the root of the repo on Snellius, run this with Python 3.9 or newer. The account and partition are from `run_assignment.sh`.

```bash
python3 chat_demo/server.py --account gpuuva088 --partition gpu_a100
```

Open your forwarded port at <http://127.0.0.1:8766>. The backend writes `{"prompt": "your message"}` as one JSONL line and submits the existing decoder job directly. On Snellius, older commands that pass `--ssh-host snellius` use this checkout for direct submission too. Add `--port PORT` to choose a different port.

## From your own computer

Use your existing Snellius SSH destination and authentication. If your SSH setup uses an authenticated multiplexed connection, open it first so the backend can run commands without a password or MFA prompt. Run this from the root of your local checkout. Update the remote path if you cloned the repo outside `~/MLOps_2027`.

```bash
SNELLIUS_HOST=your_username@snellius.surf.nl
SNELLIUS_SRC=$(ssh -T -o BatchMode=yes "$SNELLIUS_HOST" 'realpath -e "$HOME/MLOps_2027/vllm/src"') &&
python3 chat_demo/server.py \
  --ssh-host "$SNELLIUS_HOST" \
  --remote-src "$SNELLIUS_SRC" \
  --account gpuuva088 \
  --partition gpu_a100
```

Open <http://127.0.0.1:8766>. The Snellius checkout must have the updated batch job and decoder, and its `vllm/src` directory must be writable and accessible from the login and compute nodes. Omitting `--account` uses your Slurm default account. Omitting `--partition` uses the batch job’s `gpu_course` directive.

Each submission saves `prompt.jsonl`, `response.jsonl`, and `slurm-<job-id>.log` under its own `vllm/src/data/chat-*` directory. Keep the backend running until the job finishes. If the page reports an unknown submission outcome, check your jobs with `squeue --me` before restarting the backend. The log path in `scontrol show job <job-id>` identifies the job’s directory.
