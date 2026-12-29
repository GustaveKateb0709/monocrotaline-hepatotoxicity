#!/usr/bin/env python3
"""Serum biochemistry group summaries / dose Spearman tests and histopathology incidence from Open TG-GATEs official tables.

Computes animal-merged group summaries (one value per animal per marker) and lesion incidence with registered
animals per group as denominator (pathology table archives positive findings and DEAD flags only).
"""
import os, argparse
import pandas as pd
from scipy.stats import spearmanr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attribute-tsv", required=True, help="MCT subset of Open TG-GATEs official AllAttribute table (TSV)")
    ap.add_argument("--pathology-csv", required=True, help="MCT subset of open_tggates_pathology.csv")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    at = pd.read_csv(args.attribute_tsv, sep="\t", dtype=str)
    # Resolve column names across TG-GATEs export versions
    def col(cands):
        for c in cands:
            if c in at.columns:
                return c
        raise KeyError(f"Missing expected column among {cands}")
    exp_c = col(["EXP_ID"]); dose_c = col(["DOSE_LEVEL"]); per_c = col(["SACRI_PERIOD", "SACRIFICE_PERIOD"])
    ind_c = col(["INDIVIDUAL_ID"]); org_c = col(["ORGAN_ID", "ORGAN"]); bc_c = col(["BARCODE"])

    # Registered animals per group from official individual table (unique INDIVIDUAL_ID)
    reg = at[[exp_c, dose_c, per_c, ind_c]].drop_duplicates()
    reg_counts = reg.groupby([exp_c, dose_c, per_c])[ind_c].nunique().rename("registered_animals").reset_index()
    reg_counts.to_csv(os.path.join(args.out_dir, "registered_animals_per_group.csv"), index=False)

    markers = [c for c in ["ALT(IU/L)", "AST(IU/L)", "ALT", "AST", "TBIL(mg/dL)", "DBIL(mg/dL)", "Fbg(mg/dL)", "BUN(mg/dL)", "CRE(mg/dL)", "BW(g)"] if c in at.columns]
    rows = []
    dmap = {"Control": 0, "Low": 1, "Middle": 2, "High": 3}
    for mc in markers:
        tmp = at[[exp_c, dose_c, per_c, ind_c, mc]].copy()
        tmp["val"] = pd.to_numeric(tmp[mc], errors="coerce")
        g = tmp.groupby([exp_c, dose_c, per_c, ind_c], dropna=False).val.first().reset_index()
        for (exp, dl, per), sub in g.groupby([exp_c, dose_c, per_c]):
            vals = sub.val.dropna().tolist()
            cm = g[(g[exp_c] == exp) & (g[dose_c] == "Control") & (g[per_c] == per)].val.dropna().mean()
            sp_sub = g[g[exp_c] == exp][[dose_c, "val"]].copy()
            # period subset for Spearman
            sp_p = g[(g[exp_c] == exp) & (g[per_c] == per)][[dose_c, "val"]].dropna()
            sp_p["dn"] = sp_p[dose_c].map(dmap)
            rho, pv = spearmanr(sp_p.dn, sp_p.val) if len(sp_p) >= 3 and sp_p.dn.nunique() >= 2 else (float("nan"), float("nan"))
            rows.append({"EXP_ID": exp, "dose_level": dl, "period": per, "marker_column": mc, "n": len(vals),
                         "mean": float(pd.Series(vals).mean()) if vals else None,
                         "SD": float(pd.Series(vals).std(ddof=1)) if len(vals) > 1 else None,
                         "fold_vs_control_mean": (float(pd.Series(vals).mean() / cm) if (vals and cm) else None),
                         "spearman_rho": float(rho), "spearman_P": float(pv), "spearman_n": len(sp_p)})
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "serum_marker_group_and_dose_correlations.csv"), index=False)

    ph = pd.read_csv(args.pathology_csv, dtype=str, encoding="latin1")
    inc = []
    for (exp, dl, per, org), sub in ph.groupby(["EXP_ID", "DOSE_LEVEL", "SACRIFICE_PERIOD", "ORGAN"]):
        reg_row = reg_counts[(reg_counts[exp_c].astype(str).str.lstrip("0") == str(exp).lstrip("0")) & (reg_counts[dose_c] == dl) & (reg_counts[per_c] == per)]
        denom = int(reg_row.registered_animals.iloc[0]) if len(reg_row) else int(sub.INDIVIDUAL_ID.nunique())
        dead_n = sub[sub.FINDING_TYPE.str.upper().str.startswith("DEAD")].INDIVIDUAL_ID.nunique()
        for ft, fs in sub[sub.FINDING_TYPE != "DEAD"].groupby("FINDING_TYPE"):
            n_ind = fs.INDIVIDUAL_ID.nunique()
            inc.append({"ORGAN": org, "dose_level": dl, "period": per, "denominator_registered_animals": denom,
                        "finding_type": ft, "animals_with_finding_n": n_ind, "incidence_pct": round(100 * n_ind / denom, 2) if denom else None,
                        "DEAD_unique_animals": int(dead_n)})
    pd.DataFrame(inc).to_csv(os.path.join(args.out_dir, "histopathology_incidence_recomputed.csv"), index=False)
    print("Serum and histopathology summaries written.")


if __name__ == "__main__":
    main()
