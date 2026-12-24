"""NFHS CIAF economic-determinants project."""

import os
import yaml

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)
