"""Q3: display the YAML used to configure an experiment."""

import argparse

import yaml

from ml_core.utils import load_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/configs/train_config.yaml")
    args = parser.parse_args()
    print(yaml.safe_dump(load_config(args.config), sort_keys=False))
