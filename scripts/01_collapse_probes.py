#!/usr/bin/env python3
"""Collapse RMA probe-level matrices to Entrez genes before differential expression testing.

Rules:
  maxmean : select the probe with highest mean log2 intensity across all samples (primary)
  maxiqr  : select the probe with largest interquartile range across all samples
  avereps : arithmetic mean of all unambiguous probes assigned to an Entrez gene
Probes mapping to multiple Entrez IDs or lacking an Entrez ID are excluded.
Selection uses expression intensities only (blind to treatment labels and P values).
Usage: python 01_collapse_probes.py <rma_dir> <gpl_annot_dir> <out_dir>
"""
import sys, os, gzip, json
import numpy as np
import pandas as pd

DATASETS = [
    ("rat_liver_single", "rat", "GPL1355.annot.gz"),
    ("rat_liver_repeat", "rat", "GPL1355.annot.gz"),
    ("rat_kidney_single", "rat", "GPL1355.annot.gz"),
    ("rat_kidney_repeat", "rat", "GPL1355.annot.gz"),
    ("rat_invitro", "rat", "GPL1355.annot.gz"),
    ("human_invitro", "human", "GPL570.annot.gz"),
]

def parse_platform(path):
    probe_e, e_sym = {}, {}
    started = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                hdr = f.readline().rstrip("\n").split("\t")
                gi, si = hdr.index("Gene ID"), hdr.index("Gene symbol")
                started = True
                continue
            if not started:
                continue
            if line.startswith("!platform_table_end"):
                break
            p = line.rstrip("\n").split("\t")
            pid = p[0].strip()
            if not pid or len(p) <= gi:
                continue
            raw = (p[gi] or "").strip()
            eids = [] if (not raw or raw == "---") else sorted(set(x.strip() for x in raw.split("///") if x.strip() and x.strip() != "---"))
            probe_e[pid] = eids
            if si is not None and len(p) > si and len(p[gi].split("///")) == len(p[si].split("///")):
                for ee, ss in zip(p[gi].split("///"), p[si].split("///")):
                    ee, ss = ee.strip(), ss.strip()
                    if ee and ss and ss != "---":
                        e_sym.setdefault(ee, ss)
    return probe_e, e_sym

def main():
    rma_dir, annot_dir, out_root = sys.argv[1:4]
    annot = {"rat": parse_platform(os.path.join(annot_dir, "GPL1355.annot.gz")),
             "human": parse_platform(os.path.join(annot_dir, "GPL570.annot.gz"))}
    for rule in ("maxmean", "maxiqr", "avereps"):
        os.makedirs(os.path.join(out_root, rule), exist_ok=True)
        for key, sp, _ in DATASETS:
            expr = pd.read_csv(os.path.join(rma_dir, f"{key}_expr.csv"), index_col=0)
            expr.index = expr.index.astype(str)
            pe, esym = annot[sp]
            keep = [p for p in expr.index if len(pe.get(p, [])) == 1]
            sub = expr.loc[keep].copy()
            sub["entrez"] = [pe[p][0] for p in keep]
            pcols = list(expr.columns)
            if rule in ("maxmean", "maxiqr"):
                mat = sub[pcols].values.astype(float)
                score = mat.mean(axis=1) if rule == "maxmean" else (np.percentile(mat, 75, axis=1) - np.percentile(mat, 25, axis=1))
                sub["_score"] = score
                sub["_pid"] = sub.index.astype(str)
                sub = sub.sort_values(["entrez", "_score", "_pid"], ascending=[True, False, True])
                best = sub.groupby("entrez", sort=True).head(1)
                gmat = best[pcols].copy()
                gmat.index = [f"E{e}" for e in best["entrez"].astype(str)]
                meta = [{"row_id": f"E{r.entrez}", "entrez": str(r.entrez), "symbol": esym.get(str(r.entrez), ""), "selected_probe": str(r.Index)} for r in best.itertuples()]
            else:
                vals = sub.groupby("entrez", sort=True)[pcols].mean()
                gmat = vals.copy()
                gmat.index = [f"E{e}" for e in vals.index]
                meta = [{"row_id": f"E{e}", "entrez": str(e), "symbol": esym.get(str(e), ""), "selected_probe": "avereps"} for e in vals.index]
            gmat.index.name = "row_id"
            mdf = pd.DataFrame(meta).drop_duplicates("row_id").set_index("row_id").loc[gmat.index].reset_index()
            gmat.to_csv(os.path.join(out_root, rule, f"{key}_gene_expr.csv"))
            mdf.to_csv(os.path.join(out_root, rule, f"{key}_gene_index_map.csv"), index=False)

if __name__ == "__main__":
    main()
