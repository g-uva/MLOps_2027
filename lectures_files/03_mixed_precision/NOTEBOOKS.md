# Lecture 3 — Mixed Precision

The notebook follows the source handbook chapters and cites PDF viewer page numbers. Original PDFs are in `source_documents/`; original figures are embedded as attachments so they remain visible when the notebook is moved. Explanations identify source errors, repaired placeholders and added demonstrations.

## Local VS Code setup

Use Python 3.13. In this directory:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install Microsoft's Python and Jupyter extensions in VS Code, open the notebook and select `.venv` as its kernel. The named kernel in notebook metadata is a convenience; choosing your local `.venv` is sufficient. For Windows, activate with `.venv\Scripts\Activate.ps1`.

## Execution scope

CPU examples run without a GPU. CUDA FP16, TF32 and CUDA BF16 trials execute only with compatible NVIDIA hardware; unavailable modes are explicitly recorded as not run. CPU BF16 is reported separately. Timings are teaching observations including first-use overhead, not throughput benchmark claims.

Generated files are stored under `outputs/` relative to the kernel working directory. Re-running cells may update those teaching artifacts. The validation record states which conditions were actually exercised. Original lecture PDFs remain unchanged.
