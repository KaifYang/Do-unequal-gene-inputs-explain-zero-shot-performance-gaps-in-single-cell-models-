"""Read cell and gene metadata from AnnData files."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASETS = {
    "pancreas": ("pancreas_scib", "celltype", "batch", 16382, 19093),
    "pbmc12": ("pbmc_12k", "str_labels", "batch", 12039, 3346),
    "pbmc95": ("pbmc_95k", "cell_types", None, 94655, 21932),
    "tabula": ("TabulaSapiens", "cell_ontology_class", "donor", 483152, 58870),
    "immune": ("immune_global", "Manually_curated_celltype", "Donor", 329762, 36601),
}


def column(group, key):
    """Read strings from the older and newer AnnData encodings used here."""
    field = group[key]
    if field.attrs.get("encoding-type") == "nullable-string-array":
        if field["mask"][:].any():
            raise ValueError(f"Missing values in {field.name}")
        return field["values"].asstr()[:]
    if field.attrs.get("encoding-type") == "categorical":
        codes = field["codes"][:]
        categories = column(field, "categories")
    elif "__categories" in group and key in group["__categories"]:
        codes = field[:]
        categories = column(group["__categories"], key)
    else:
        return field.asstr()[:] if field.dtype.kind in "OS" else field[:].astype(str)
    if (codes < 0).any():
        raise ValueError(f"Missing category in {field.name}")
    return categories[codes]


