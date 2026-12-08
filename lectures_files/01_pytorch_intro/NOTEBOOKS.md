# Lecture 1 study notebooks

- `PyTorch_Introduction_I.ipynb`: handbook Part I, including `l1_1.py` and the `l1_1_big.py` extension.
- `PyTorch_Introduction_II.ipynb`: handbook Part II, including `l1_2.py` and executable data profiling.

Use the Python 3.13 (MLOps assignments) kernel and Run All. Source PDFs are in `source_documents/`; each section cites PDF viewer page numbers and explains its code. Original source figures are embedded as attachments, with attribution. Generated figures use executable code. Known differences between figures and printed code are explained.

PCAM: set PCAM_DATA_PATH if the HDF5 files are not in the project data/pcam directory. Default training uses 64/32 real train/validation examples. Profiling uses 4,096 sampled images and all training labels; set PROFILE_LIMIT=None for full image statistics. Sample figures are labelled accordingly. The original Python scripts are retained. Earlier split notebooks are archived under `.notebook_backups/` on the remote server.
