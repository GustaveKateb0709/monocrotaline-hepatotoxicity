#!/usr/bin/env python3
"""Microarray quality control: probe-level RLE, pairwise Pearson correlations, PCA and technical outlier screen.

Pre-specified technical outlier criteria:
  probe RLE interquartile range > 0.5, |probe RLE median| > 0.2, or minimum within-group Pearson r < 0.95.
Writes per-array metrics, dataset summaries and outlier flags as CSV tables.
"""
import os, argparse, glob
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rma-dir", required=True, help="Directory with <dataset>_expr.csv (probe RMA log2 matrix, first col probe ID, others barcodes)")
    ap.add_argument("--gene-matrix-dir", required=True, help="Directory with <dataset>_gene_expr.csv (collapsed gene matrix)")
    ap.add_argument("--metadata-dir", required=True, help="Directory with <dataset>_sample_metadata.csv (BARCODE, DOSE_LEVEL, SACRI_PERIOD)")
    ap.add_argument("--datasets", nargs="+", default=["rat_liver_single", "rat_liver_repeat", "rat_kidney_single", "rat_kidney_repeat", "rat_invitro", "human_invitro"])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    arr_rows, ds_rows, out_rows = [], [], []
    for ds in args.datasets:
        mat = pd.read_csv(os.path.join(args.gene_matrix_dir, f"{ds}_gene_expr.csv"), dtype=str).set_index("row_id").astype(float)
        meta = pd.read_csv(os.path.join(args.metadata_dir, f"{ds}_sample_metadata.csv"), dtype=str).set_index("BARCODE")
        cols = [c for c in mat.columns if c in meta.index]
        mat = mat[cols]
        m = meta.loc[cols]
        X = mat.values

        probe_rma = pd.read_csv(os.path.join(args.rma_dir, f"{ds}_expr.csv"), dtype=str)
        first_col = probe_rma.columns[0]
        probe_rma = probe_rma.set_index(first_col).astype(float)
        pcols = [c for c in probe_rma.columns if c in cols]
        Xp = probe_rma[pcols].values
        Rp = Xp - np.median(Xp, axis=1, keepdims=True)
        rle_med = np.array([float(np.median(Rp[:, pcols.index(bc)])) for bc in cols])
        rle_iqr = np.array([float(np.percentile(Rp[:, pcols.index(bc)], 75) - np.percentile(Rp[:, pcols.index(bc)], 25)) for bc in cols])

        corr = np.corrcoef(X.T)
        np.fill_diagonal(corr, np.nan)
        Xc = X - X.mean(axis=1, keepdims=True)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        vexp = (S ** 2) / ((S ** 2).sum()) * 100.0
        scores = Vt.T * S

        wg_min_r = []
        n_flag = 0
        for i, bc in enumerate(cols):
            dz, per = m.loc[bc, "DOSE_LEVEL"], m.loc[bc, "SACRI_PERIOD"]
            grp_bcs = m[(m.DOSE_LEVEL == dz) & (m.SACRI_PERIOD == per)].index.tolist()
            idxs = [cols.index(b) for b in grp_bcs if b != bc]
            wr = float(np.min(corr[i, idxs])) if idxs else float("nan")
            wg_min_r.append(wr)
            r_flag = (abs(rle_med[i]) > 0.2) or (rle_iqr[i] > 0.5)
            o_flag = bool(r_flag or (wr < 0.95))
            n_flag += int(o_flag)
            arr_rows.append({"dataset": ds, "BARCODE": bc, "dose": dz, "period": per,
                             "array_median_log2": float(np.median(X[:, i])), "rle_median": float(rle_med[i]),
                             "rle_iqr": float(rle_iqr[i]), "within_group_min_r": wr, "all_array_min_r": float(np.nanmin(corr[i]))})
            out_rows.append({"dataset": ds, "BARCODE": bc, "r_flag_rle": bool(r_flag), "flag_within_r_lt_0.95": bool(wr < 0.95), "any_outlier_flag": o_flag})

        ds_rows.append({
            "dataset": ds, "n_arrays": len(cols), "PC1_var_explained_pct": round(float(vexp[0]), 2),
            "PC2_var_explained_pct": round(float(vexp[1]), 2),
            "probe_RLE_median_range": f"{rle_med.min():.4f} to {rle_med.max():.4f}",
            "probe_RLE_IQR_min_max": f"{rle_iqr.min():.3f} to {rle_iqr.max():.3f}",
            "median_probe_RLE_IQR": round(float(np.median(rle_iqr)), 3),
            "min_within_group_Pearson_r": round(min(wg_min_r), 4),
            "n_arrays_flagged_as_outliers": n_flag,
        })
    pd.DataFrame(arr_rows).to_csv(os.path.join(args.out_dir, "microarray_qc_per_array_rle_and_correlations.csv"), index=False)
    pd.DataFrame(ds_rows).to_csv(os.path.join(args.out_dir, "microarray_qc_dataset_pca_rle_summary.csv"), index=False)
    pd.DataFrame(out_rows).to_csv(os.path.join(args.out_dir, "microarray_qc_outlier_screening_detail.csv"), index=False)
    print("QC tables written.")


if __name__ == "__main__":
    main()
