"""Centralized repository-relative paths for simulation inputs and outputs."""

from pathlib import Path


# Resolve paths relative to this file so scripts work from any current working directory.
PYTHON_FILES_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PYTHON_FILES_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "Results"
SEED_FIELDS_DIR = RESULTS_DIR / "Seed_fields"
MRI_DYNAMO_DIR = RESULTS_DIR / "MRI_dynamo_amps"
