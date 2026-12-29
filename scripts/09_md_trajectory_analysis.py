#!/usr/bin/env python3
"""Trajectory analysis (PBC-corrected RMSD, RMSF, ligand COM shift and pocket contacts) for one MD system.

Reproduces the trajectory statistics reported in Table 4 / Table S10 and the time series files in
results/md_mmgbsa/time_series/ for a completed 100-ns production trajectory.

Method (clean_pbc_minimg_triclinic_v1):
  1. Make molecules whole on the full system: `gmx trjconv -pbc mol` on default group System (group 0),
     so protein and ligand are each internally intact across periodic boundaries.
  2. Extract C-alpha and ligand heavy-atom subsets from that trajectory with `-pbc none` (pure coordinate
     selection; no additional PBC translation of individual atoms) at `extract_dt_ps` resolution.
  3. Least-squares Kabsch alignment of C-alpha coordinates to production frame t=0, followed by exact
     3x3 triclinic minimum-image convention on fitted ligand coordinate differences (ligand RMSD) and
     ligand center-of-mass displacement relative to the starting pose.
  4. Per-residue C-alpha RMSF over [start_ns, end_ns], using the aligned coordinates.
  5. Minimum-image ligand-protein contacts directly on raw `md.xtc` via `gmx mindist` (-d 0.4 nm):
     pocket-contact frame fraction = fraction of sampled frames with >= min_contacts (default 5)
     protein heavy-atom contacts.

Usage:
  python 09_md_trajectory_analysis.py <run_dir> <complex_gro> <out_dir> [--sys-name NAME] [--start-ns 10] [--end-ns 100]

Arguments:
  run_dir      Directory containing production `md.tpr` and `md.xtc` (same atom ordering as complex.gro).
  complex_gro  Solvated starting structure (`complex.gro` in topologies_gromacs/<system>/); used to define
               C-alpha, amino-acid heavy-atom and ligand heavy-atom index groups.
  out_dir      Output directory for ca_rmsd_0_<end>.xvg, lig_rmsd_0_<end>.xvg, ca_rmsf_<start>_<end>.xvg
               and rmsd_summary.json.

Dependencies: Python 3 with numpy, and GROMACS (`gmx`) findable via --gmx, $GMX_HOME/bin, or PATH.
"""
import os, sys, json, math, re, shutil, tempfile, argparse, subprocess
import numpy as np

AA3 = set("ALA ARG ASN ASP CYS CYX CYM GLN GLU GLY HIS HID HIE HIP ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
METHOD_VER = "clean_pbc_minimg_triclinic_v1"
METHOD_NOTE = ("Full-system trjconv -pbc mol on System, -pbc none subset extraction, Kabsch C-alpha fit "
               "to production frame t=0, exact triclinic minimum-image ligand RMSD; contacts via gmx mindist on raw md.xtc.")


def find_gmx(cli_gmx=None):
    if cli_gmx:
        return os.path.abspath(cli_gmx)
    env_gmx = os.environ.get("GMX")
    if env_gmx and os.path.isfile(env_gmx):
        return env_gmx
    gh = os.environ.get("GMX_HOME")
    if gh:
        cand = os.path.join(gh, "bin", "gmx")
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("gmx")
    if found:
        return found
    raise RuntimeError("gmx not found; pass --gmx /path/to/gmx or set GMX_HOME")


def run_gmx(gmx, args, cwd, inp):
    r = subprocess.run([gmx] + args, cwd=cwd, input=inp, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"gmx {args[0]} rc={r.returncode}: {(r.stdout + r.stderr)[-800:]}")
    return r


def box_matrix(bx_vals):
    b = [float(x) for x in bx_vals]
    if len(b) == 3:
        return np.diag(b)
    v0 = np.array([b[0], b[3], b[4]])
    v1 = np.array([b[5], b[1], b[6]])
    v2 = np.array([b[7], b[8], b[2]])
    return np.vstack([v0, v1, v2])


def min_img(d, M, Minv):
    f = d @ Minv
    f -= np.round(f)
    return f @ M


def read_xvg(p):
    return [[float(x) for x in l.split()] for l in open(p) if not l.startswith(("#", "@")) and l.strip()]


def write_xvg(path, x_label, y_label, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'# "{y_label}"\n@    title "{y_label}"\n@    xaxis  label "{x_label}"\n@    yaxis  label "{y_label}"\n@TYPE xy\n')
        for r in rows:
            f.write(f"{r[0]:10.4f} {r[1]:12.6f}\n")


def compute_trajectory_stats(run_dir, gro_path, out_dir, sys_name=None, start_ns=10.0, end_ns=100.0,
                             lig_resname="LIG", extract_dt_ps=20.0, contact_interval_ps=200.0,
                             contact_cutoff_nm=0.4, min_contacts=5, gmx_path=None, work_dir=None, keep_work=False):
    gmx = find_gmx(gmx_path)
    run_dir = os.path.abspath(run_dir)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    tpr = os.path.join(run_dir, "md.tpr")
    xtc = os.path.join(run_dir, "md.xtc")
    for p in (tpr, xtc, gro_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing required input: {p}")
    assert end_ns > start_ns and extract_dt_ps > 0 and contact_interval_ps > 0, "Invalid time window or sampling interval"

    own_work = work_dir is None
    work = os.path.abspath(work_dir) if work_dir else tempfile.mkdtemp(prefix=f"md_rmsd_{sys_name or 'sys'}_")
    os.makedirs(work, exist_ok=True)
    try:
        # Atom group indices from starting coordinates (1-based for GROMACS index files)
        with open(gro_path, encoding="utf-8") as f:
            cg = f.read().splitlines()
        ng = int(cg[1].strip())
        ca, ligh, ph, ca_resnum = [], [], [], []
        for i in range(ng):
            l = cg[2 + i]
            rn, an = l[5:10].strip(), l[10:15].strip()
            idx = i + 1
            if rn in AA3:
                if an == "CA":
                    ca.append(idx)
                    try:
                        ca_resnum.append(int(l[0:5]))
                    except ValueError:
                        ca_resnum.append(len(ca))
                if not an.startswith("H"):
                    ph.append(idx)
            elif rn == lig_resname and not an.startswith("H"):
                ligh.append(idx)
        nca, nl = len(ca), len(ligh)
        assert nca > 10 and nl > 0, f"Unexpected selection sizes: n_ca={nca}, n_lig_heavy={nl}"

        # Step 1: full System -pbc mol on default groups (group 0 = System)
        run_gmx(gmx, ["trjconv", "-f", xtc, "-s", tpr, "-o", "whole_sys.xtc", "-pbc", "mol"], work, "0\n")

        # Step 2: subset C_ALPHA + LIG_HEAVY with -pbc none (pure coordinate selection)
        sub_idx = ca + ligh
        with open(os.path.join(work, "sub.ndx"), "w") as f:
            f.write("[ SUB ]\n")
            for k in range(0, len(sub_idx), 15):
                f.write(" ".join(map(str, sub_idx[k:k + 15])) + "\n")
        run_gmx(gmx, ["trjconv", "-f", "whole_sys.xtc", "-s", tpr, "-n", "sub.ndx", "-o", "sub.gro",
                      "-pbc", "none", "-b", "0", "-e", str(int(round(end_ns * 1000.0))),
                      "-dt", f"{extract_dt_ps:g}"], work, "SUB\n")

        ref_ca = ref_lig = None
        ca_series, lig_raw_series, lig_min_series = [], [], []
        win_ca_fit, com_series = [], []
        t_last = 0.0
        pos = 0
        with open(os.path.join(work, "sub.gro"), encoding="utf-8") as f:
            lines = f.read().splitlines()
        Ltot = len(lines)
        t_lo_ms, t_hi_ms = start_ns - 1e-3, end_ns + 1e-3
        t_tail_lo = end_ns - 10.0 - 1e-3
        while pos < Ltot:
            if not lines[pos].strip():
                pos += 1
                continue
            if pos + 2 >= Ltot:
                break
            tl = lines[pos]
            n = int(float(lines[pos + 1].strip().split()[0]))
            assert n == nca + nl, f"Subset frame atom count {n} != expected {nca + nl}"
            blk = lines[pos + 2: pos + 2 + n]
            bx_line = lines[pos + 2 + n]
            arr = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in blk], dtype=np.float64)
            M = box_matrix(bx_line.split())
            Minv = np.linalg.inv(M)
            if ref_ca is None:
                ref_ca = arr[:nca].copy()
                ref_lig = arr[nca:nca + nl].copy()
            P_ca = arr[:nca]
            Pc = P_ca - P_ca.mean(axis=0)
            Qc = ref_ca - ref_ca.mean(axis=0)
            U, S, Vt = np.linalg.svd(Pc.T @ Qc)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
            P_fit = Pc @ R.T + ref_ca.mean(axis=0)
            ca_r = float(np.sqrt(np.mean(np.sum((P_fit - ref_ca) ** 2, axis=1))))
            lig_fit = (arr[nca:] - P_ca.mean(axis=0)) @ R.T + ref_ca.mean(axis=0)
            diff = lig_fit - ref_lig
            lg_raw = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
            dmin = min_img(diff, M, Minv)
            lg_min = float(np.sqrt(np.mean(np.sum(dmin ** 2, axis=1))))
            dcmin = min_img((lig_fit.mean(axis=0) - ref_lig.mean(axis=0)).reshape(1, 3), M, Minv)[0]
            com_s = float(np.linalg.norm(dcmin))
            mt = re.search(r"t=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", tl)
            t_ns = (float(mt.group(1)) / 1000.0) if mt else (len(ca_series) * extract_dt_ps / 1000.0)
            t_last = t_ns
            ca_series.append((round(t_ns, 3), ca_r))
            lig_raw_series.append((round(t_ns, 3), lg_raw))
            lig_min_series.append((round(t_ns, 3), lg_min))
            if t_lo_ms <= t_ns <= t_hi_ms:
                win_ca_fit.append(P_fit)
                com_series.append(com_s)
            pos += (2 + n + 1)

        win_ca_vals = [v for t, v in ca_series if t_lo_ms <= t <= t_hi_ms]
        win_lg_min = [v for t, v in lig_min_series if t_lo_ms <= t <= t_hi_ms]
        win_lg_raw = [v for t, v in lig_raw_series if t_lo_ms <= t <= t_hi_ms]
        assert len(win_ca_vals) == len(win_ca_fit) == len(com_series), "Window list length mismatch"
        assert len(win_ca_vals) >= 10, f"Too few frames in analysis window [{start_ns}, {end_ns}] ns: {len(win_ca_vals)}"

        ca_tail = [v for t, v in ca_series if t_tail_lo <= t <= t_hi_ms]
        lg_tail = [v for t, v in lig_min_series if t_tail_lo <= t <= t_hi_ms]

        stacked = np.stack(win_ca_fit, axis=0)
        mean_pos = stacked.mean(axis=0)
        rmsf = np.sqrt(np.mean(np.sum((stacked - mean_pos) ** 2, axis=2), axis=0))
        rmsf_mean = float(rmsf.mean())

        # Contacts on raw md.xtc at native GROMACS PBC minimum image
        with open(os.path.join(work, "mind.ndx"), "w") as f:
            for nm, idx in (("LIG_HEAVY", ligh), ("PROT_HEAVY", ph)):
                f.write(f"[ {nm} ]\n")
                for k in range(0, len(idx), 15):
                    f.write(" ".join(map(str, idx[k:k + 15])) + "\n")
        run_gmx(gmx, ["mindist", "-f", xtc, "-s", tpr, "-n", "mind.ndx", "-od", "mind.xvg", "-on", "ncon.xvg",
                      "-d", f"{contact_cutoff_nm:g}", "-b", str(int(round(start_ns * 1000.0))),
                      "-e", str(int(round(end_ns * 1000.0))), "-dt", f"{contact_interval_ps:g}"],
                work, "LIG_HEAVY\nPROT_HEAVY\n")
        mind_v = [r[1] for r in read_xvg(os.path.join(work, "mind.xvg"))]
        ncon_v = [r[1] for r in read_xvg(os.path.join(work, "ncon.xvg"))]
        assert len(mind_v) > 0 and len(mind_v) == len(ncon_v), "mindist output frame mismatch"
        contact_frac = float(sum(1 for c in ncon_v if c >= min_contacts) / len(ncon_v))

        summary = {
            "sys_name": sys_name or os.path.basename(os.path.normpath(run_dir)),
            "method_version": METHOD_VER,
            "method_note": METHOD_NOTE,
            "prod_ns": round(t_last, 3),
            "window_lo_ns": round(start_ns, 3),
            "window_hi_ns": round(end_ns, 3),
            "n_ca_atoms": nca,
            "n_lig_heavy_atoms": nl,
            "n_frames_total": len(ca_series),
            "n_frames_window": len(win_ca_vals),
            "last_time_ns": round(t_last, 3),
            "ca_rmsd_win_mean_nm": round(float(np.mean(win_ca_vals)), 4),
            "ca_rmsd_win_sd_nm": round(float(np.std(win_ca_vals, ddof=1)), 4),
            "lig_rmsd_win_mean_nm": round(float(np.mean(win_lg_min)), 4),
            "lig_rmsd_win_sd_nm": round(float(np.std(win_lg_min, ddof=1)), 4),
            "lig_rmsd_unwrapped_mean_nm": round(float(np.mean(win_lg_raw)), 4),
            "ca_rmsd_last10_mean_nm": round(float(np.mean(ca_tail)), 4) if ca_tail else None,
            "lig_rmsd_last10_mean_nm": round(float(np.mean(lg_tail)), 4) if lg_tail else None,
            "mean_ca_rmsf_win_nm": round(rmsf_mean, 4),
            "median_ca_rmsf_win_nm": round(float(np.median(rmsf)), 4),
            "max_ca_rmsf_win_nm": round(float(np.max(rmsf)), 4),
            "lig_com_shift_mean_nm": round(float(np.mean(com_series)), 4),
            "lig_com_shift_median_nm": round(float(np.median(com_series)), 4),
            "pocket_contact_frame_frac": round(contact_frac, 4),
            "lig_prot_min_dist_mean_nm": round(float(np.mean(mind_v)), 4),
            "lig_prot_min_dist_median_nm": round(float(np.median(mind_v)), 4),
            "mean_contact_count_lt_0_4nm": round(float(np.mean(ncon_v)), 2),
            "contact_sampled_frames": len(mind_v),
        }

        end_tag = f"{end_ns:g}"
        write_xvg(os.path.join(out_dir, f"ca_rmsd_0_{end_tag}.xvg"), "Time (ns)", "C-alpha RMSD (nm)", ca_series)
        write_xvg(os.path.join(out_dir, f"lig_rmsd_0_{end_tag}.xvg"), "Time (ns)",
                  "Ligand heavy-atom RMSD (nm, minimum image)", lig_min_series)
        write_xvg(os.path.join(out_dir, f"ca_rmsf_{start_ns:g}_{end_tag}.xvg"), "Residue",
                  f"C-alpha RMSF {start_ns:g}-{end_tag} ns (nm)",
                  list(zip(ca_resnum[:len(rmsf)], [float(x) for x in rmsf])))
        with open(os.path.join(out_dir, "rmsd_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary
    finally:
        if own_work and not keep_work:
            shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Minimum-image MD trajectory analysis matching manuscript protocol (10-100 ns).")
    ap.add_argument("run_dir", help="Directory containing production md.tpr and md.xtc")
    ap.add_argument("complex_gro", help="Path to starting complex.gro (defines atom selections)")
    ap.add_argument("out_dir", help="Output directory")
    ap.add_argument("--sys-name", type=str, default=None, help="System label (default: basename of run_dir)")
    ap.add_argument("--start-ns", type=float, default=10.0)
    ap.add_argument("--end-ns", type=float, default=100.0)
    ap.add_argument("--lig-resname", type=str, default="LIG")
    ap.add_argument("--extract-dt-ps", type=float, default=20.0)
    ap.add_argument("--contact-interval-ps", type=float, default=200.0)
    ap.add_argument("--contact-cutoff-nm", type=float, default=0.4)
    ap.add_argument("--min-contacts", type=int, default=5)
    ap.add_argument("--gmx", type=str, default=None, help="Path to gmx executable (or set GMX_HOME)")
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--keep-work", action="store_true")
    args = ap.parse_args()
    s = compute_trajectory_stats(
        args.run_dir, args.complex_gro, args.out_dir, sys_name=args.sys_name,
        start_ns=args.start_ns, end_ns=args.end_ns, lig_resname=args.lig_resname,
        extract_dt_ps=args.extract_dt_ps, contact_interval_ps=args.contact_interval_ps,
        contact_cutoff_nm=args.contact_cutoff_nm, min_contacts=args.min_contacts,
        gmx_path=args.gmx, work_dir=args.work_dir, keep_work=args.keep_work,
    )
    print(json.dumps({"sys_name": s["sys_name"], "ca_rmsd_win_mean_nm": s["ca_rmsd_win_mean_nm"],
                      "lig_rmsd_win_mean_nm": s["lig_rmsd_win_mean_nm"],
                      "pocket_contact_frame_frac": s["pocket_contact_frame_frac"]}))


if __name__ == "__main__":
    main()
