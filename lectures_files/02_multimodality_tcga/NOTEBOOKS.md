# Lecture 2.2 — Multimodal Learning and TCGA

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

The default Dataset/visualisation run uses an explicitly labelled synthetic schema fixture. To use real course data, set TCGA_EMBEDDINGS_PATH and TCGA_LABELS_PATH. The assumed pickle maps patient IDs to one or more numeric embedding vectors; labels CSV requires patient_id and cancer_type. No TCGA data is bundled. vLLM calls are disabled by default; generated SLURM scripts are syntax-checked but not submitted. Verify the container version and flags before running on allocated cluster hardware.

Generated files are stored under `outputs/` relative to the kernel working directory. Re-running cells may update those teaching artifacts. The validation record states which conditions were actually exercised. Original lecture PDFs remain unchanged.
