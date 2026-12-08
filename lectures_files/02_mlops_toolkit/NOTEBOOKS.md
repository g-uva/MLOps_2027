# Lecture 2.1 — MLOps Toolkit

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

The complete default run trains a small synthetic classifier, records its metrics, saves/restores a checkpoint, validates an ONNX export and writes TensorBoard/MLflow records locally. No remote tracking account is required.

Generated files are stored under `outputs/` relative to the kernel working directory. Re-running cells may update those teaching artifacts. The validation record states which conditions were actually exercised. Original lecture PDFs remain unchanged.
