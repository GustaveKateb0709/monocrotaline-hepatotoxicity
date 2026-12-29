#!/usr/bin/env python3
"""Target-candidate recovery versus genome background and target-set sensitivity Fisher tests.

Input files expected under working directory (or pass paths):
  --mapping-csv     Target ortholog mapping table (human_symbol, human_entrez, mapping_type, rat_entrez, rat_symbol)
  --limma-dir       Directory containing per-rule subdirectories (maxmean, maxiqr, avereps) with <dataset>_limma_genes.tsv
  --core66-json     JSON with lists of main_core (66) and pool_main (97) human symbols
  --ot-csv          Open Targets associations table (symbol, score, disease_id)
  --out-dir         Output directory for result CSV tables

Only pairwise dose_vs_control rows are used for union significance (dose_trend rows in limma output are excluded).
"""
import os, json, argparse
import pandas as pd
from scipy.stats import fisher_exact

DS_META = [
    ("rat_liver_single", "rat", ("High", "6 hr")),
    ("rat_liver_repeat", "rat", ("High", "8 day")),
    ("rat_kidney_single", "rat", ("High", "6 hr")),
    ("rat_kidney_repeat", "rat", ("High", "15 day")),
    ("rat_invitro", "rat", ("High", "8 hr")),
    ("human_invitro", "human", ("High", "8 hr")),
]


def safe_fisher(table, alt="greater"):
    (a, b), (c, d) = table
    if a + b == 0 or a + c == 0:
        return float("nan"), 1.0
    return fisher_exact(table, alternative=alt)


def compute_rec(target_hum, rule, mode, set_label, m_lookup, h_offsym2e, cache):
    rat_targets, hum_targets = set(), set()
    for hs in target_hum:
        r = m_lookup.get(hs)
        he = h_offsym2e.get(hs.upper(), "")
        if r:
            if mode == "strict_1to1" and r["mapping_type"] == "1:1_ortholog" and r["rat_entrez"]:
                rat_targets.add(str(r["rat_entrez"]))
            if mode == "include_non1to1" and r["mapping_type"] in ("1:1_ortholog", "non_1:1_ortholog_or_paralog") and r["rat_entrez"]:
                rat_targets.add(str(r["rat_entrez"]))
        if he:
            hum_targets.add(he)
    rows = []
    for ds, sp, (dz, per) in DS_META:
        df, present, sig_all = cache[(rule, ds)]
        tset = rat_targets if sp == "rat" else hum_targets
        on_arr = tset & present
        a = len(on_arr & sig_all)
        tab_u = [[a, len(on_arr) - a], [len(sig_all) - a, (len(present) - len(on_arr)) - (len(sig_all) - a)]]
        ORu, pu = safe_fisher(tab_u, "greater")
        _, pu2 = safe_fisher(tab_u, "two-sided")
        subp = df[(df.dose == dz) & (df.period == per)]
        sp_set = set(subp[subp["adj.P.Val"] < 0.05].entrez_str.unique())
        ap = len(on_arr & sp_set)
        tab_p = [[ap, len(on_arr) - ap], [len(sp_set) - ap, (len(present) - len(on_arr)) - (len(sp_set) - ap)]]
        ORp, pp = safe_fisher(tab_p, "greater")
        _, pp2 = safe_fisher(tab_p, "two-sided")
        rows.append({
            "target_set_definition": set_label, "mapping_mode": mode, "collapsing_rule": rule,
            "dataset": ds, "human_candidates_in_set": len(target_hum), "measurable_n": len(on_arr),
            "sig_union_n": a, "sig_union_pct": round(100 * a / len(on_arr), 1) if len(on_arr) else 0.0,
            "bg_sig_pct": round(100 * len(sig_all) / len(present), 2),
            "OR_union": round(ORu, 3), "P_union_onesided": pu, "P_union_twosided": pu2,
            "primary_contrast": f"{dz} {per}", "primary_sig_n": ap,
            "primary_sig_pct": round(100 * ap / len(on_arr), 1) if len(on_arr) else 0.0,
            "bg_primary_sig_pct": round(100 * len(sp_set) / len(present), 2),
            "OR_primary": round(ORp, 3), "P_primary_onesided": pp, "P_primary_twosided": pp2,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping-csv", required=True)
    ap.add_argument("--limma-dir", required=True)
    ap.add_argument("--core-json", required=True)
    ap.add_argument("--ot-csv", required=True)
    ap.add_argument("--stp-symbols-json", required=True, help="JSON list of the 93 clean SwissTargetPrediction symbols")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    mdf = pd.read_csv(args.mapping_csv, dtype=str).fillna("")
    m_lookup = {r["human_symbol"]: r for r in mdf.to_dict("records")}
    h_offsym2e = {r["human_symbol"].upper(): str(r["human_entrez"]) for r in mdf.to_dict("records") if str(r["human_entrez"])}
    cfg = json.load(open(args.core_json))
    core66, pool97 = cfg["core_main"], cfg["pool_main"]
    stp93 = set(json.load(open(args.stp_symbols_json)))
    ot = pd.read_csv(args.ot_csv)
    ot_all_syms = set(ot.symbol)
    score_max = ot.groupby("symbol")["score"].max().to_dict()
    spec3 = set(ot[ot.disease_id != "MONDO_0005155"].symbol)
    # compound candidates in spec3
    spec3_set = sorted(set(pool97) & spec3)

    sens = [
        ("Main core (66 candidates)", core66),
        ("No cirrhosis term (3 specific disease terms)", spec3_set),
        ("Open Targets association score >= 0.05", sorted(set(pool97) & {g for g, v in score_max.items() if v >= 0.05})),
        ("Open Targets association score >= 0.1", sorted(set(pool97) & {g for g, v in score_max.items() if v >= 0.1})),
        ("Open Targets association score >= 0.2", sorted(set(pool97) & {g for g, v in score_max.items() if v >= 0.2})),
        ("SwissTargetPrediction only (no ChEMBL additions)", sorted(set(pool97) & stp93 & ot_all_syms)),
        ("ChEMBL direct evidence only (no SwissTargetPrediction)", sorted(set(pool97) - stp93)),
        ("No Open Targets disease filter (full 97 compound pool)", pool97),
        ("Leave out hepatic veno-occlusive disease", sorted(set(pool97) & set(ot[ot.disease_id != "MONDO_0019514"].symbol))),
        ("Leave out hepatotoxicity", sorted(set(pool97) & set(ot[ot.disease_id != "EFO_0011052"].symbol))),
        ("Leave out drug-induced liver injury", sorted(set(pool97) & set(ot[ot.disease_id != "MONDO_0005359"].symbol))),
        ("Leave out cirrhosis of the liver", spec3_set),
    ]
    cache = {}
    for rule in ("maxmean", "maxiqr", "avereps"):
        for ds, _, _ in DS_META:
            d = pd.read_csv(os.path.join(args.limma_dir, f"limma_{rule}", f"{ds}_limma_genes.tsv"), sep="\t")
            d = d[d.analysis.str.startswith("dose_vs_control")].copy()
            d["entrez_str"] = d["row_id"].astype(str).str.replace("E", "", regex=False)
            cache[(rule, ds)] = (d, set(d.entrez_str.unique()), set(d[d["adj.P.Val"] < 0.05].entrez_str.unique()))

    out = []
    for label, tset in sens:
        for rule, mode in [("maxmean", "strict_1to1"), ("maxmean", "include_non1to1"), ("maxiqr", "strict_1to1"), ("avereps", "strict_1to1")]:
            rows = compute_rec(tset, rule, mode, label, m_lookup, h_offsym2e, cache)
            for r in rows:
                r["Jaccard_overlap_with_main_66"] = round(len(set(tset) & set(core66)) / len(set(tset) | set(core66)), 4)
            out.extend(rows)
    pd.DataFrame(out).to_csv(os.path.join(args.out_dir, "target_set_sensitivity_fisher_tests.csv"), index=False)
    print("Wrote sensitivity Fisher tests:", len(out), "rows")


if __name__ == "__main__":
    main()
