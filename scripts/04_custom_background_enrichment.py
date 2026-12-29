#!/usr/bin/env python3
"""Custom-background hypergeometric pathway enrichment for rat DEG lists.

Uses human official symbols mapped through bijective NCBI 1:1 ortholog pairs of all tested rat genes
as the statistical background universe (N = 13,163 for Rat230_2 strict collapsing) instead of the whole
human genome. Downloads official Enrichr GMT libraries if local GMT paths are not provided.

Library download URLs (run with curl):
  https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=KEGG_2021_Human
  https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022
"""
import os, gzip, json, argparse, urllib.request
import pandas as pd
from scipy.stats import hypergeom


def load_gmt(path):
    terms = {}
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        terms[parts[0].strip()] = {g.strip().upper() for g in parts[1:] if g.strip()}
    return terms


def bh_adjust(pvals):
    import numpy as np
    pv = list(pvals)
    m = len(pv)
    order = sorted(range(m), key=lambda i: pv[i])
    q = [1.0] * m
    prev = 1.0
    for rank_from_end in range(m - 1, -1, -1):
        idx = order[rank_from_end]
        val = pv[idx] * m / (rank_from_end + 1)
        prev = min(prev, val)
        q[idx] = min(prev, 1.0)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limma-tsv", required=True, help="Collapsed rat limma results table (row_id E<Entrez>, analysis, dose, period, logFC, adj.P.Val)")
    ap.add_argument("--ortholog-tsv", required=True, help="Two-column human_entrez rat_entrez 1:1 ortholog pairs with header")
    ap.add_argument("--human-gene-info", required=True, help="NCBI Homo_sapiens.gene_info.gz")
    ap.add_argument("--gmt-kegg", default="KEGG_2021_Human.gmt")
    ap.add_argument("--gmt-reactome", default="Reactome_2022.gmt")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    for lib, p in [("KEGG_2021_Human", args.gmt_kegg), ("Reactome_2022", args.gmt_reactome)]:
        if not os.path.exists(p):
            urllib.request.urlretrieve(f"https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName={lib}", p)
    libs = {"KEGG_2021_Human": load_gmt(args.gmt_kegg), "Reactome_2022": load_gmt(args.gmt_reactome)}

    h_e2s = {}
    with gzip.open(args.human_gene_info, "rt") as f:
        for line in f:
            if line.startswith("#"): continue
            p = line.rstrip("\n").split("\t")
            if p[0] == "9606": h_e2s[p[1]] = p[2].upper()
    r2h = {}
    od = pd.read_csv(args.ortholog_tsv, sep="\t", dtype=str)
    for r in od.itertuples(index=False):
        r2h[str(r[1])] = str(r[0])

    df = pd.read_csv(args.limma_tsv, sep="\t")
    df = df[df.analysis.str.startswith("dose_vs_control")].copy()
    df["he"] = [r2h.get(str(x).lstrip("E"), "") for x in df.row_id]
    df["hs"] = df.he.map(h_e2s)
    universe = set(df.hs.dropna().unique())
    N = len(universe)

    rows = []
    for (dz, per), sub in df.groupby(["dose", "period"]):
        for direc in ("up", "down"):
            q = sub[sub["adj.P.Val"] < 0.05]
            q = q[q.logFC > 0] if direc == "up" else q[q.logFC < 0]
            qset = set(q.hs.dropna().unique()) & universe
            if not qset:
                continue
            n = len(qset)
            pvals, meta = [], []
            for libname, terms in libs.items():
                for tname, tg in terms.items():
                    tu = tg & universe
                    K = len(tu)
                    if K < 5:
                        continue
                    k = len(qset & tu)
                    pv = float(hypergeom.sf(k - 1, N, K, n)) if k > 0 else 1.0
                    pvals.append(pv)
                    meta.append((libname, tname, K, k, ";".join(sorted(qset & tu))))
            qvals = bh_adjust(pvals)
            for i, (libname, tname, K, k, gstr) in enumerate(meta):
                rows.append({"dose": dz, "period": per, "direction": direc, "library": libname, "term": tname,
                             "N_universe": N, "n_query_in_universe": n, "K_term_in_universe": K,
                             "k_overlap": k, "p_value": pvals[i], "adj_p_BH": qvals[i], "overlap_genes": gstr})
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"Wrote {len(rows)} custom-background enrichment rows (universe N={N})")


if __name__ == "__main__":
    main()
