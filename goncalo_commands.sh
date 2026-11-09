
# assignment_1
MY_ENV=".venv"

module load 2025
module load Python/3.13.1-GCCcore-14.2.0
module load matplotlib/3.10.3-gfbf-2025a
python -m venv $MY_ENV
source $MY_ENV/bin/activate

pip install torch
# This should be installed before just to run it minimally. We're not installing the whole env for now.
pip install numpy
# python # this should give an error.

python -c "import torch; print(f'Pytorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# 3.1.1 Snellius SLURM