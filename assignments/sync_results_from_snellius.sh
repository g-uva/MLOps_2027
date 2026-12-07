#!/usr/bin/env bash
# Run this local copy to refresh the shared-folder reports after queued jobs finish.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
rsync -av 'snellius.surf.nl:MLOps_2027/assignments/' "$script_dir/"
