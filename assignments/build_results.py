"""Build answer appendices from real artefacts; never substitute example results."""

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def table(frame):
    cols = list(frame.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(
                "n/a"
                if v is None or pd.isna(v)
                else (f"{v:.6g}" if isinstance(v, float) else str(v))
                for v in row
            )
            + " |"
        )
    return "\n".join(lines)


def main():
    a1 = Path("assignments/assignment_1")
    a2 = Path("assignments/assignment_2")
    submissions = a2 / "evidence/submissions.json"
    job_note = ""
    if submissions.exists():
        records = json.loads(submissions.read_text())
        ids = [r["job_id"] for r in records if r.get("job_id")]
        state = subprocess.run(
            [
                "sacct",
                "-j",
                ",".join(ids),
                "--format=JobID,Submit,Start,End,Elapsed,State,ExitCode",
                "--parsable2",
            ],
            capture_output=True,
            text=True,
        )
        (a2 / "evidence/sacct.txt").write_text(state.stdout + state.stderr)
        job_note = (
            "## Slurm execution status\n\nCourse partitions were rejected because this account's budget covers standard partitions. CPU uses rome; GPU uses gpu_h100. These are not course-partition measurements.\n\n```text\n"
            + state.stdout
            + state.stderr
            + "\n```\n"
        )

    sections = ["# Assignment 2 — measured execution results\n"]
    one = ["# Assignment 1 — Q7–Q9 execution results\n", job_note]
    sections.append(job_note)
    audit = a1 / "evidence/eda/pcam_audit.json"
    if audit.exists():
        data = json.loads(audit.read_text())
        rows = []
        for split, result in data["splits"].items():
            rows.append(
                {
                    "split": split,
                    "samples": result["samples"],
                    "negative": result["class_counts"][0],
                    "positive": result["class_counts"][1],
                    "dtype": result["pixel_dtype"],
                    "sampled invalid tiles": result["sampled_invalid_images"],
                }
            )
        text = (
            "## Observed dataset\n\n"
            + table(pd.DataFrame(rows))
            + "\n\nThe full label counts are exact; corruption/overlap checks sample images. Original balanced PCAM is installed, not the verified poisoned course release.\n"
        )
        one.append(text)
        sections.append(text)
    for name in ["pytest.txt", "mlp_check.txt", "lint.txt"]:
        path = a1 / "evidence" / name
        one.append(
            f"## {name}\n\n```text\n{path.read_text() if path.exists() else 'Not yet recorded.'}\n```\n"
        )
    manifest_file = a2 / "evidence/runs.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        rows = []
        for run in map(Path, manifest["seeds"]):
            cfg = yaml.safe_load((run / "config.yaml").read_text())
            best = (
                pd.read_csv(run / "metrics.csv")
                .sort_values("val_average_precision", ascending=False, kind="stable")
                .iloc[0]
            )
            rows.append(
                {
                    "seed": cfg["seed"],
                    "AP": best.val_average_precision,
                    "PR-AUC": best.val_pr_auc,
                    "F2": best.val_fbeta,
                    "validation loss": best.val_loss,
                }
            )
        frame = pd.DataFrame(rows)
        sections.append(
            "## Three-seed validation results\n\n"
            + table(frame)
            + "\n\nMean and sample standard deviation:\n\n"
            + table(
                frame.drop(columns="seed")
                .agg(["mean", "std"])
                .reset_index(names="statistic")
            )
            + "\n"
        )
        repeat = a2 / "evidence/reproducibility.json"
        sections.append(
            "## Identical-configuration repeat\n\n```json\n"
            + repeat.read_text()
            + "```\n\nThese two runs use scur0961; group-member login repeats remain outstanding.\n"
        )
        run = Path(manifest["seeds"][0])
        metrics = pd.read_csv(run / "metrics.csv")
        env = json.loads((run / "environment.json").read_text())
        text = (
            "## Three complete epochs (seed 42)\n\n"
            + table(metrics[["epoch", "train_loss", "val_loss", "learning_rate"]])
            + f"\n\nJob: {env['slurm_job_id']}; node: `{env['hostname']}`; GPU: {env['gpu']}. Run: `{run}`.\n"
        )
        one.append(text)
        first, last = metrics.iloc[0], metrics.iloc[-1]
        one.append(
            f"Validation loss changed from {first.val_loss:.6f} to {last.val_loss:.6f}; training loss changed from {first.train_loss:.6f} to {last.train_loss:.6f}. This is a three-epoch observation, not proof of convergence or clinical quality.\n"
        )
        gradient_rows = []
        for run in map(Path, manifest["seeds"]):
            steps = pd.read_csv(run / "steps.csv")
            gradient_rows.append(
                {
                    "run": run.name,
                    "minimum": steps.gradient_norm.min(),
                    "median": steps.gradient_norm.median(),
                    "maximum": steps.gradient_norm.max(),
                }
            )
        sections.append(
            "## Per-step gradient norms\n\n"
            + table(pd.DataFrame(gradient_rows))
            + "\n\n![Gradient norms and LR](evidence/three_seeds/learning_curves.png)\n"
        )
        champion = Path(manifest["champion"])
        cfg = yaml.safe_load((champion / "config.yaml").read_text())
        sections.append(
            f"## Champion selected on validation\n\nRun: `{champion}`.\n\n```yaml\n{yaml.safe_dump(cfg)}\n```\n"
        )
        search = pd.read_csv(a2 / "evidence/search/sweep.csv")
        sections.append(
            table(search)
            + "\n\n![Hyperparameter correlations](evidence/search/sweep_correlation.png)\n"
        )
        report = json.loads((a2 / "evidence/champion_test.json").read_text())
        sections.append(
            "## Test evaluation at the validation-selected threshold\n\n```json\n"
            + json.dumps(report, indent=2)
            + "\n```\n"
        )
        sections.append(
            f"F2 improvement over the measured training-majority baseline: {report['fbeta'] - report['majority_baseline_fbeta']:.6f}; accuracy difference: {report['accuracy'] - report['majority_baseline_accuracy']:.6f}. Threshold {report['validation_threshold']:.6f}; test F2 at 0.5 is {report['default_threshold_fbeta']:.6f}.\n\n![PR and confusion matrix](evidence/champion_test_metrics.png)\n\n![False positives and negatives](evidence/champion_test_errors.png)\n"
        )
        chosen = report["classification_report"]["1"]
        default = report["default_threshold_classification_report"]["1"]
        sections.append(
            f"At the validation-selected threshold, test precision is {chosen['precision']:.6f} and recall {chosen['recall']:.6f}. "
            f"At threshold 0.5, precision is {default['precision']:.6f} and recall {default['recall']:.6f}. "
            f"The precision difference is {chosen['precision'] - default['precision']:+.6f} and recall difference {chosen['recall'] - default['recall']:+.6f}. "
            f"For context, always predicting positive gives test F2 {report['all_positive_baseline_fbeta']:.6f}.\n"
        )
        model_dir = a2 / "model"
        model_dir.mkdir(exist_ok=True)
        shutil.copy2(champion / "best_model.pt", model_dir / "best_model.pt")
        shutil.copy2(champion / "config.yaml", model_dir / "config.yaml")
        for name in ["environment.json", "requirements.txt", "source.zip"]:
            shutil.copy2(champion / name, model_dir / name)
        portable = (champion / "requirements.txt").read_text().splitlines()
        (model_dir / "requirements-portable.txt").write_text(
            "\n".join("-e ." if line.startswith("-e ") else line for line in portable)
            + "\n"
        )
        run_paths = manifest["seeds"] + [manifest["repeat"]] + manifest["grid"]
        for recorded in run_paths:
            source = Path(recorded)
            destination = a2 / "evidence/runs" / source.name
            destination.mkdir(parents=True, exist_ok=True)
            for name in [
                "config.yaml",
                "environment.json",
                "metrics.csv",
                "steps.csv",
                "validation_pr.csv",
                "requirements.txt",
            ]:
                shutil.copy2(source / name, destination / name)
            (destination / "checkpoint_location.txt").write_text(
                str((source / "best_model.pt").resolve()) + "\n"
            )
        baseline_dir = a1 / "evidence/runtime"
        baseline_dir.mkdir(exist_ok=True)
        for name in [
            "config.yaml",
            "environment.json",
            "metrics.csv",
            "steps.csv",
            "validation_pr.csv",
            "requirements.txt",
        ]:
            shutil.copy2(Path(manifest["seeds"][0]) / name, baseline_dir / name)

        start_marker, end_marker = (
            "<!-- MEASURED_RESULTS_START -->",
            "<!-- MEASURED_RESULTS_END -->",
        )
        champion_val = json.loads((a2 / "evidence/champion_valid.json").read_text())
        summary = (
            f"{start_marker}\n## Measured champion results\n\n"
            f"Selected run: `{champion}`. Hidden widths: {cfg['model']['hidden_units']}; "
            f"batch size: {cfg['data']['batch_size']}; initial learning rate: {cfg['training']['learning_rate']}.\n\n"
            f"Validation AP: {champion_val['average_precision']:.6f}; validation F2: {champion_val['fbeta']:.6f}. "
            f"Held-out test AP: {report['average_precision']:.6f}; test F2: {report['fbeta']:.6f}. "
            f"The fixed threshold {report['validation_threshold']:.6f} was selected on validation.\n\n"
            "Retrain with `python experiments/train.py --config assignments/assignment_2/model/config.yaml --data-path data/pcam --device cuda`. "
            "These results use the original balanced PCAM release and H100 hardware, not the poisoned course release. "
            "They do not establish clinical suitability.\n"
            f"{end_marker}"
        )
        readme = Path("README.md")
        text = readme.read_text()
        if start_marker in text:
            before, after = text.split(start_marker, 1)
            text = before + summary + after.split(end_marker, 1)[1]
        else:
            text += "\n" + summary + "\n"
        readme.write_text(text)

    else:
        message = "## Training evidence\n\nThe training suite has not yet written a completed run manifest. No completed three-seed search or champion is claimed. Check the recorded Slurm jobs and logs.\n"
        sections.append(message)
        one.append(message)
        # A completed baseline can answer Assignment 1 before the full search ends.
        for candidate in sorted(
            Path("experiments/results/assignment_runs").glob("seed-42-*"), reverse=True
        ):
            try:
                baseline = pd.read_csv(candidate / "metrics.csv")
                steps = pd.read_csv(candidate / "steps.csv")
            except (FileNotFoundError, pd.errors.EmptyDataError):
                continue
            if len(baseline) < 3 or steps.empty:
                continue
            subprocess.run(
                [
                    __import__("sys").executable,
                    "scripts/plotting/plot_results_csv.py",
                    str(candidate),
                    "--output",
                    str(a1 / "evidence/training"),
                ],
                check=True,
            )
            env = json.loads((candidate / "environment.json").read_text())
            one.append(
                "## Completed three-epoch baseline\n\n"
                + table(baseline[["epoch", "train_loss", "val_loss", "learning_rate"]])
                + f"\n\nJob {env['slurm_job_id']}; node `{env['hostname']}`; GPU {env['gpu']}. Run `{candidate}`.\n"
            )
            first, last = baseline.iloc[0], baseline.iloc[-1]
            one.append(
                f"Validation loss changed from {first.val_loss:.6f} to {last.val_loss:.6f}; training loss changed from {first.train_loss:.6f} to {last.train_loss:.6f}. This short run supports learning but does not establish convergence.\n\n![Recorded losses](evidence/training/learning_curves.png)\n\n![Batch losses](evidence/training/batch_loss.png)\n"
            )
            break

    benchmarks = []
    for path in sorted((a2 / "evidence").glob("benchmark_*.json")):
        result = json.loads(path.read_text())
        benchmarks.append(
            {
                k: result[k]
                for k in [
                    "device",
                    "model",
                    "batch_size",
                    "parameters",
                    "images_per_second",
                    "peak_cuda_allocated_bytes",
                    "slurm_job_id",
                    "hostname",
                ]
            }
        )
    if benchmarks:
        frame = pd.DataFrame(benchmarks)
        sections.append("## Measured forward-only throughput\n\n" + table(frame) + "\n")
        frame.to_csv(a2 / "evidence/benchmark_summary.csv", index=False)
        fig, axis = plt.subplots()
        for (device, model), group in frame.groupby(["device", "model"]):
            group = group.sort_values("batch_size")
            axis.plot(
                group.batch_size,
                group.images_per_second,
                marker="o",
                label=f"{device}/{model}",
            )
        axis.set(xlabel="Batch size", ylabel="Images/s", xscale="log")
        axis.legend()
        fig.tight_layout()
        fig.savefig(a2 / "evidence/benchmark_scaling.png", dpi=140)
        plt.close(fig)
    else:
        sections.append(
            "## Throughput\n\nNo measured benchmark artefacts recorded yet.\n"
        )
    sections.append(
        "## Remaining external evidence\n\n- Confirmed poisoned course dataset, if required for assessment.\n- Group member identities and same-config runs from their accounts.\n- Genuine team PR reviews and hosted CI pass.\n- Publishing the final README/checkpoint/report to the selected group repository.\n"
    )
    for folder, content in [(a1, one), (a2, sections)]:
        (folder / "execution_results.md").write_text("\n".join(content))


if __name__ == "__main__":
    main()
