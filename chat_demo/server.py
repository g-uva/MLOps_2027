import argparse
import json
import re
import shlex
import socket
import subprocess
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Optional
from uuid import uuid4


QUEUED = {"PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD"}
FAILED = {
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}
TERMINAL = FAILED | {"COMPLETED"}


@dataclass
class Job:
    directory: str
    job_id: Optional[str] = None
    status: str = "Queued"
    active: bool = True
    response: str = ""
    error: str = ""

    def fail(self, message, active=False):
        self.status = "Failed"
        self.active = active
        self.error = message


class ChatServer(ThreadingHTTPServer):
    def __init__(self, settings):
        super().__init__(("127.0.0.1", settings.port), ChatHandler)
        self.settings = settings
        self.job = None
        self.lock = Lock()
        self.page = Path(__file__).with_name("index.html").read_bytes()

    def run_on_snellius(self, args, input_text=""):
        cwd = self.settings.remote_src
        if self.settings.ssh_host:
            args = [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "--",
                self.settings.ssh_host,
                f"cd {shlex.quote(cwd)} && exec {shlex.join(args)}",
            ]
            cwd = None
        return subprocess.run(
            args,
            cwd=cwd,
            input=input_text,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )

    def write_prompt(self, job, input_path, prompt):
        payload = json.dumps({"prompt": prompt}) + "\n"
        if self.settings.ssh_host:
            upload = f"umask 077 && mkdir -p data && mkdir {job.directory} && cat > {input_path}"
            self.run_on_snellius(["sh", "-c", upload], payload).check_returncode()
        else:
            path = Path(self.settings.remote_src) / input_path
            path.parent.parent.mkdir(mode=0o700, exist_ok=True)
            path.parent.mkdir(mode=0o700)
            path.write_text(payload, encoding="utf-8")

    def submit(self, prompt):
        self.job = job = Job(f"data/chat-{uuid4().hex}")
        input_path = f"{job.directory}/prompt.jsonl"
        output_path = f"{job.directory}/response.jsonl"
        try:
            self.write_prompt(job, input_path, prompt)
        except subprocess.TimeoutExpired:
            job.fail("SSH timed out while uploading the prompt. No job was submitted.")
            return
        except subprocess.CalledProcessError as error:
            detail = " ".join(error.stderr.splitlines())[:240]
            job.fail(f"Could not upload the prompt to Snellius. {detail}".rstrip())
            return
        except OSError as error:
            job.fail(f"Could not save the prompt. {error.strerror}")
            return

        sbatch = ["sbatch", "--parsable", f"--output={job.directory}/slurm-%j.log"]
        if self.settings.account:
            sbatch.append(f"--account={self.settings.account}")
        if self.settings.partition:
            sbatch.append(f"--partition={self.settings.partition}")
        sbatch.extend(
            ["slurm_jobs/batch_inference_decoder.job", input_path, output_path]
        )
        unknown = f"Submission outcome unknown. Check Snellius for {job.directory}."
        try:
            result = self.run_on_snellius(sbatch)
        except subprocess.TimeoutExpired:
            job.fail(unknown, active=True)
            return
        except OSError as error:
            job.fail(f"Could not start the submission command. {error.strerror}")
            return

        job_id = result.stdout.strip().rsplit("\n", 1)[-1].partition(";")[0]
        if result.returncode == 0 and re.fullmatch(r"[0-9]+", job_id):
            job.job_id = job_id
        elif result.returncode == 0 or (
            self.settings.ssh_host and result.returncode == 255
        ):
            job.fail(unknown, active=True)
        else:
            detail = result.stderr.strip().rsplit("\n", 1)[-1][:240]
            job.fail(detail or "Could not submit the Slurm job.")

    def poll(self):
        job = self.job
        if job is None or not job.active or job.job_id is None:
            return
        try:
            self.poll_slurm(job)
        except (OSError, subprocess.SubprocessError):
            job.error = "Could not check Snellius. Retrying."

    def poll_slurm(self, job):
        queue = self.run_on_snellius(
            [
                "squeue",
                "--local",
                "--me",
                "--noheader",
                "--states=all",
                "--format=%i|%T",
            ]
        )
        queue.check_returncode()
        state = ""
        for line in queue.stdout.splitlines():
            job_id, _, state_name = line.strip().partition("|")
            if job_id == job.job_id:
                state = state_name
                break

        if not state or state in TERMINAL:
            accounting = self.run_on_snellius(
                [
                    "sacct",
                    "--noheader",
                    "--parsable2",
                    "--allocations",
                    f"--jobs={job.job_id}",
                    "--format=State%32",
                ]
            )
            accounting.check_returncode()
            fields = accounting.stdout.split()
            state = fields[0].rstrip("+") if fields else ""

        job.error = ""
        if state == "COMPLETED":
            self.read_response(job)
        elif state in FAILED:
            job.fail(f"Slurm reported {state}.")
        elif state:
            job.status = "Queued" if state in QUEUED else "Running"

    def read_response(self, job):
        result = self.run_on_snellius(["cat", f"{job.directory}/response.jsonl"])
        if self.settings.ssh_host and result.returncode == 255:
            result.check_returncode()
        try:
            output = json.loads(result.stdout) if result.returncode == 0 else None
        except ValueError:
            output = None
        response = output.get("report") if isinstance(output, dict) else None
        if isinstance(response, str) and response.strip() and not output.get("error"):
            job.active = False
            job.status = "Done"
            job.response = response
        else:
            job.fail("The decoder did not save a response. Check the Slurm log.")


class ChatHandler(BaseHTTPRequestHandler):
    def send_body(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.send_body(status, "application/json", json.dumps(payload).encode("utf-8"))

    def valid_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in (
            "127.0.0.1",
            "localhost",
            f"127.0.0.1:{port}",
            f"localhost:{port}",
        )

    def do_GET(self):
        if not self.valid_host():
            self.send_error(403)
        elif self.path == "/":
            self.send_body(200, "text/html; charset=utf-8", self.server.page)
        elif self.path == "/job":
            with self.server.lock:
                self.server.poll()
                job = asdict(self.server.job) if self.server.job else None
            self.send_json(200, job)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.valid_host():
            self.send_error(403)
            return
        if self.path != "/job":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Expected a JSON prompt."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 64 * 1024:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            prompt = payload.get("prompt") if isinstance(payload, dict) else None
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError
        except ValueError:
            self.send_json(400, {"error": "Enter a prompt under 64 KiB."})
            return

        with self.server.lock:
            if self.server.job and self.server.job.active:
                status = 409
            else:
                self.server.submit(prompt)
                status = 200
            job = asdict(self.server.job)
        self.send_json(status, job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local chat demo for Snellius")
    parser.add_argument(
        "--ssh-host", help="Existing SSH destination from your computer"
    )
    parser.add_argument("--remote-src", help="Absolute Snellius vllm/src path")
    parser.add_argument("--account", help="Slurm account override")
    parser.add_argument("--partition", help="Slurm partition override")
    parser.add_argument("--port", type=int, default=8766, help="Local HTTP port")
    settings = parser.parse_args()
    if settings.ssh_host in (
        "snellius",
        "snellius.surf.nl",
    ) and socket.getfqdn().endswith(".snellius.surf.nl"):
        # Older launch commands passed an SSH destination and example path on Snellius.
        print("Running on Snellius. Using this checkout for direct Slurm submission.")
        settings.ssh_host = None
        settings.remote_src = None
    if settings.ssh_host and not settings.remote_src:
        parser.error("--remote-src is required with --ssh-host")
    if not settings.remote_src:
        settings.remote_src = str(Path(__file__).resolve().parents[1] / "vllm" / "src")
    if not settings.remote_src.startswith("/"):
        parser.error("--remote-src must be an absolute path on Snellius")

    with ChatServer(settings) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
