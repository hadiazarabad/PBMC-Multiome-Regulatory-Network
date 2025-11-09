import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Tuple

import h5py
import numpy as np
import pandas as pd
import requests
from scipy import sparse


DATA_URL = "https://cf.10xgenomics.com/samples/cell-arc/1.0.0/pbmc_granulocyte_sorted_3k/pbmc_granulocyte_sorted_3k_filtered_feature_bc_matrix.h5"
DESTINATION_PATH = Path("data/pbmc_multiome.h5")
OUTPUT_DIR = Path("data")
MAX_CELLS = 400
MAX_GENES = 250
MAX_PEAKS = 300

def download_h5(
    url: str,
    dest: Path,
    chunk_size: int = 1 << 20,
):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    fh.write(chunk)
    return dest

def read_matrix(path: Path):
    with h5py.File(path, "r") as h5:
        matrix_group = h5["matrix"]
        data = matrix_group["data"][:]
        indices = matrix_group["indices"][:]
        indptr = matrix_group["indptr"][:]
        shape = matrix_group["shape"][:]

        mat = sparse.csc_matrix((data, indices, indptr), shape=tuple(shape))

        def decode(arr: Iterable[bytes]):
            return np.array([x.decode("utf-8") for x in arr])

        meta = {
            "barcodes": decode(matrix_group["barcodes"][:]),
        }
        features = matrix_group["features"]
        for key in ["feature_type", "genome", "id", "interval", "name"]:
            meta[key] = decode(features[key][:])

    return mat, meta


def subset_data(
    matrix: sparse.csr_matrix,
    meta: Dict[str, np.ndarray],
    max_cells: int = 400,
    max_genes: int = 250,
    max_peaks: int = 300,
    random_seed: int = 42,
):
    rng = np.random.default_rng(random_seed)

    feature_type = meta["feature_type"]
    barcodes = meta["barcodes"]

    gene_mask = feature_type == "Gene Expression"
    peak_mask = feature_type == "Peaks"

    gene_indices = np.where(gene_mask)[0]
    gene_intervals = np.array(meta["interval"])[gene_indices]
    valid_gene_mask = gene_intervals != "NA"
    gene_indices = gene_indices[valid_gene_mask]
    gene_intervals = gene_intervals[valid_gene_mask]

    peak_indices = np.where(peak_mask)[0]
    peak_intervals = np.array(meta["interval"])[peak_indices]
    valid_peak_mask = peak_intervals != "NA"
    peak_indices = peak_indices[valid_peak_mask]
    peak_intervals = peak_intervals[valid_peak_mask]

    if len(gene_indices) == 0 or len(peak_indices) == 0:
        raise RuntimeError("Feature metadata missing gene or peak entries.")

    cell_indices = np.arange(len(barcodes))
    if len(cell_indices) > max_cells:
        cell_indices = np.sort(rng.choice(cell_indices, size=max_cells, replace=False))

    sub_matrix = matrix[:, cell_indices]

    gene_matrix = sub_matrix[gene_indices, :]
    peak_matrix = sub_matrix[peak_indices, :]

    # pick most active genes/peaks by total counts
    gene_sums = np.asarray(gene_matrix.sum(axis=1)).ravel()
    top_gene_idx = np.argsort(gene_sums)[::-1][:max_genes]
    peak_sums = np.asarray(peak_matrix.sum(axis=1)).ravel()
    top_peak_idx = np.argsort(peak_sums)[::-1][:max_peaks]

    gene_matrix = gene_matrix[top_gene_idx, :]
    peak_matrix = peak_matrix[top_peak_idx, :]

    gene_names = meta["name"][gene_indices][top_gene_idx]
    gene_ids = meta["id"][gene_indices][top_gene_idx]
    gene_intervals = gene_intervals[top_gene_idx]
    peak_names = meta["name"][peak_indices][top_peak_idx]
    peak_intervals = peak_intervals[top_peak_idx]

    # ensure gene names unique by appending Ensembl IDs on duplicates
    gene_df_index = []
    seen = {}
    for name, gid in zip(gene_names, gene_ids):
        base = name if name else gid
        count = seen.get(base, 0)
        if count:
            label = f"{base}_{count+1}"
        else:
            label = base
        seen[base] = count + 1
        gene_df_index.append(label)

    gene_df = pd.DataFrame(
        gene_matrix.toarray(),
        index=gene_df_index,
        columns=barcodes[cell_indices],
    )

    peak_df = pd.DataFrame(
        peak_matrix.toarray(),
        index=peak_names,
        columns=barcodes[cell_indices],
    )

    return {
        "rna": gene_df,
        "atac": peak_df,
        "gene_names": np.array(gene_df_index),
        "gene_ids": gene_ids,
        "peak_intervals": peak_intervals,
        "gene_intervals": gene_intervals,
    }

def parse_interval(interval: str):
    match = re.match(r"(chr[^:]+):(\d+)-(\d+)", interval)# regex to match the interval format (picked from stackoverflow)
    if not match:
        raise ValueError(f"Unrecognized interval format: {interval}")
    chrom, start, end = match.groups()
    return chrom, int(start), int(end)

def build_annotations(subset):
    gene_records = []
    for name, gid, interval in zip(
        subset["gene_names"], subset["gene_ids"], subset["gene_intervals"]
    ):
        chrom, start, end = parse_interval(interval)
        gene_records.append(
            {
                "gene": name,
                "gene_id": gid,
                "chr": chrom,
                "start": start,
                "end": end,
                "tss": start,
            }
        )

    peak_records = []
    for peak_label, interval in zip(subset["atac"].index, subset["peak_intervals"]):
        chrom, start, end = parse_interval(interval)
        peak_records.append(
            {
                "peak": peak_label,
                "chr": chrom,
                "start": start,
                "end": end,
                "center": start + (end - start) // 2,
            }
        )

    return pd.DataFrame(gene_records), pd.DataFrame(peak_records)

def save_outputs(
    subset: Dict[str, pd.DataFrame],
    gene_annot: pd.DataFrame,
    peak_annot: pd.DataFrame,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    subset["rna"].to_csv(out_dir / "test_rna_data.csv")
    subset["atac"].to_csv(out_dir / "test_atac_data.csv")
    gene_annot.to_csv(out_dir / "gene_annotations.csv", index=False)
    peak_annot.to_csv(out_dir / "peak_annotations.csv", index=False)

    summary = {
        "n_cells": subset["rna"].shape[1],
        "n_genes": subset["rna"].shape[0],
        "n_peaks": subset["atac"].shape[0],
        "total_gene_counts": float(subset["rna"].values.sum()),
        "total_peak_counts": float(subset["atac"].values.sum()),
    }
    summary_path = out_dir / "multiome_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary_path


download_h5(DATA_URL, DESTINATION_PATH)
matrix, meta = read_matrix(DESTINATION_PATH)
subset = subset_data(
    matrix,
    meta,
    max_cells=MAX_CELLS,
    max_genes=MAX_GENES,
    max_peaks=MAX_PEAKS,
)
gene_annot, peak_annot = build_annotations(subset)
save_outputs(subset, gene_annot, peak_annot, OUTPUT_DIR)