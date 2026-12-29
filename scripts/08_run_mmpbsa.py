#!/usr/bin/env python3
"""MM/GBSA free-energy estimation from a completed GROMACS production trajectory (AmberTools MMPBSA.py).

Defaults reproduce the manuscript analysis window: 10-100 ns at 400 ps intervals (226 frames).
Pipeline (identical to the production calculations reported in the manuscript):
  1. Build dry complex/receptor/ligand Amber topologies from the full LEaP prmtop with ParmEd
     (strip :WAT,Na+,Cl-) and assert exact receptor+ligand atom-order identity.
  2. Make molecules whole with `gmx trjconv -pbc mol` on the full System group (index 0, selected via
     numeric group id on default groups) using the matched production `md.tpr`, extracting
     [start_ns, end_ns] at `interval_ps` resolution.
  3. Strip solvent and ions with `cpptraj` into a NetCDF trajectory (`dry.nc`).
  4. Verify covalent geometry in every extracted frame: non-metal bonds < 2.6 A (allowing thermal
     fluctuations including disulfides) and Fe coordination bonds < 3.2 A.
  5. Run native MMPBSA.py (sander backend, igb=8 GBneck2, saltcon=0.15 M, single-trajectory approximation)
     with endframe set to the exact number of frames in dry.nc.
  6. Compute mean, population SD (ddof=0) and SEM = SD/sqrt(N) from the Differences block of perframe.csv
     (rounded to 4 decimals) and write MMGBSA_summary.json together with the per-frame geometry check summary.

Usage:
  python 08_run_mmpbsa.py <run_dir> <full_prmtop> <out_dir> [work_dir] [--start-ns 10] [--end-ns 100] [--interval-ps 400] [--sys-name NAME]

Arguments:
  run_dir      Directory containing production `md.tpr` and `md.xtc`.
  full_prmtop  Explicit-solvent Amber topology from LEaP matching the simulated system (`LIG` = ligand residue name).
  out_dir      Output directory for FINAL_RESULTS_MMPBSA.dat, perframe.csv, mmgbsa.in and MMGBSA_summary.json.
  work_dir     Scratch directory (default: a fresh system temporary directory).
  --sys-name   System label written to MMGBSA_summary.json (default: basename of run_dir).

Environment:
  AMBERHOME (and/or GMX_HOME) bin directories are searched first for gmx, cpptraj, MMPBSA.py and sander,
  falling back to executables on PATH.
"""
import os, sys, math, json, time, shutil, argparse, subprocess, re
import numpy as np
import parmed

MMGBSA_KEYS = ("VDWAALS", "EEL", "EGB", "ESURF", "DELTA G gas", "DELTA G solv", "DELTA TOTAL")


def summarize_perframe(perframe_path, dat_path=None):
    """Summarize the Differences block of MMPBSA.py perframe.csv (mean, ddof=0 SD, SEM = SD/sqrt(N)).

    Values are rounded to 4 decimals. If dat_path is given, cross-checks the computed means against
    the 2-decimal averages printed in FINAL_RESULTS_MMPBSA.dat (tolerance 0.02 kcal/mol).
    """
    pf_lines = open(perframe_path, encoding="utf-8").read().splitlines()
    # Locate the Differences header block (contains DELTA G gas, DELTA G solv and DELTA TOTAL columns)
    hdr_indices = []
    for i, ln in enumerate(pf_lines):
        if ln.startswith("Frame #,"):
            cols = [c.strip() for c in ln.split(",")]
            if all(k in cols for k in ("DELTA G gas", "DELTA G solv", "DELTA TOTAL")):
                hdr_indices.append(i)
    assert hdr_indices, "Differences header block not found in perframe.csv"
    hi = hdr_indices[-1]
    cols = [c.strip() for c in pf_lines[hi].split(",")]
    rows = []
    for ln in pf_lines[hi + 1:]:
        parts = ln.strip().split(",")
        if len(parts) != len(cols):
            continue
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            continue
    assert rows, "No numeric frame rows found in perframe.csv Differences block"
    arr = np.array(rows, dtype=np.float64)
    n_f = float(arr.shape[0])
    stats = {}
    for key in MMGBSA_KEYS:
        ci = cols.index(key)
        v = arr[:, ci]
        mean_v = float(np.mean(v))
        sd_v = float(np.std(v, ddof=0))
        stats[key + "_avg"] = round(mean_v, 4)
        stats[key + "_sd"] = round(sd_v, 4)
        stats[key + "_sem"] = round(sd_v / math.sqrt(n_f), 4)
        if dat_path and os.path.isfile(dat_path):
            txt = open(dat_path, encoding="utf-8").read()
            di = txt.find("Differences (Complex - Receptor - Ligand):")
            seg = txt[di:] if di >= 0 else txt
            num_re = re.compile(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?")
            for line in seg.splitlines():
                st = line.strip()
                if st.startswith(key) and (len(st) == len(key) or st[len(key)].isspace()):
                    nums = num_re.findall(st[len(key):])
                    if len(nums) >= 3:
                        assert abs(mean_v - float(nums[0])) < 0.02, (
                            f"{key} perframe mean {mean_v:.4f} disagrees with .dat average {nums[0]}")
                    break
    return stats


def find_exe(name):
    homes = [os.environ.get("AMBERHOME"), os.environ.get("GMX_HOME")]
    for h in homes:
        if h:
            cand = os.path.join(h, "bin", name)
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"Required executable not found in AMBERHOME/GMX_HOME/PATH: {name}")


def main():
    ap = argparse.ArgumentParser(description="MM/GBSA estimation matching manuscript protocol (10-100 ns, 226 frames).")
    ap.add_argument("run_dir")
    ap.add_argument("full_prmtop")
    ap.add_argument("out_dir")
    ap.add_argument("work_dir", nargs="?", default=None)
    ap.add_argument("--start-ns", type=float, default=10.0)
    ap.add_argument("--end-ns", type=float, default=100.0)
    ap.add_argument("--interval-ps", type=float, default=400.0)
    ap.add_argument("--sys-name", type=str, default=None)
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    out_dir = os.path.abspath(args.out_dir)
    work = os.path.abspath(args.work_dir) if args.work_dir else os.path.join(
        __import__("tempfile").gettempdir(), f"mmpbsa_{os.path.basename(out_dir)}_{os.getpid()}")
    os.makedirs(work, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    env = dict(os.environ)
    amber_home = os.environ.get("AMBERHOME")
    if amber_home:
        env["AMBERHOME"] = amber_home
        env["PATH"] = f"{os.path.join(amber_home, 'bin')}:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{os.path.join(amber_home, 'lib')}:{env.get('LD_LIBRARY_PATH', '')}"

    tpr = os.path.join(run_dir, "md.tpr")
    xtc = os.path.join(run_dir, "md.xtc")
    for p in (tpr, xtc, args.full_prmtop):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing required input: {p}")

    t_lo_ps = int(round(args.start_ns * 1000.0))
    t_hi_ps = int(round(args.end_ns * 1000.0))
    dt_ps = float(args.interval_ps)
    assert t_hi_ps > t_lo_ps and dt_ps > 0, "Invalid extraction window or interval"

    prod_ns = float(args.end_ns)
    sp = os.path.join(run_dir, "production_summary.json")
    if os.path.isfile(sp):
        try:
            prod_ns = float(json.load(open(sp)).get("prod_ns", prod_ns))
        except Exception:
            pass

    shutil.copy2(args.full_prmtop, os.path.join(work, "full.prmtop"))

    # 1. Dry topologies with strict atom-order verification
    prep_code = r"""
import parmed
pw = parmed.load_file('full.prmtop')
pw.strip(':WAT,Na+,Cl-')
pr = parmed.load_file('full.prmtop'); pr.strip(':WAT,Na+,Cl-'); pr.strip(':LIG')
pl = parmed.load_file('full.prmtop'); pl.strip('!(:LIG)')
assert len(pr.atoms) + len(pl.atoms) == len(pw.atoms), 'Receptor+Ligand count != complex solute count'
for i, a in enumerate(pr.atoms):
    assert a.name == pw.atoms[i].name, f'Receptor atom {i} name mismatch'
for i, a in enumerate(pl.atoms):
    assert a.name == pw.atoms[len(pr.atoms) + i].name, f'Ligand atom {i} name mismatch'
pw.save('complex_dry.prmtop', overwrite=True)
pr.save('receptor_dry.prmtop', overwrite=True)
pl.save('ligand_dry.prmtop', overwrite=True)
print(f'PRM_OK solute_atoms={len(pw.atoms)} rec_atoms={len(pr.atoms)} lig_atoms={len(pl.atoms)}')
"""
    r0 = subprocess.run([sys.executable, "-c", prep_code], cwd=work, env=env, capture_output=True, text=True)
    if r0.returncode != 0:
        raise RuntimeError("ParmEd topology preparation failed: " + r0.stdout + r0.stderr)
    print(r0.stdout.strip(), flush=True)

    # 2. Make full system molecules whole with matched md.tpr and extract window
    gmx = find_exe("gmx")
    r1 = subprocess.run([gmx, "trjconv", "-f", xtc, "-s", tpr, "-o", "whole_mol.xtc", "-pbc", "mol",
                         "-b", str(t_lo_ps), "-e", str(t_hi_ps), "-dt", f"{dt_ps:g}"],
                        cwd=work, env=env, input=b"0\n", capture_output=True)
    if r1.returncode != 0:
        raise RuntimeError("gmx trjconv failed: " + r1.stderr.decode(errors="replace")[-500:])

    # 3. Strip solvent with cpptraj into NetCDF
    with open(os.path.join(work, "prep.nc.in"), "w") as f:
        f.write("parm full.prmtop\ntrajin whole_mol.xtc\nstrip :WAT,Na+,Cl-\ntrajout dry.nc netcdf\nrun\n")
    cpptraj = find_exe("cpptraj")
    r2 = subprocess.run([cpptraj, "-i", "prep.nc.in"], cwd=work, env=env, capture_output=True, text=True)
    if r2.returncode != 0 or not os.path.isfile(os.path.join(work, "dry.nc")):
        raise RuntimeError("cpptraj solvent stripping failed: " + (r2.stdout + r2.stderr)[-600:])

    # 4. Covalent geometry check on every extracted frame (same thresholds as manuscript: <2.6 A non-metal, <3.2 A Fe)
    chk_code = r"""
import scipy.io, math, parmed
nc = scipy.io.netcdf_file("dry.nc", "r", mmap=False)
coords_all = nc.variables["coordinates"].data
pw = parmed.load_file("complex_dry.prmtop")
max_nonmetal = 0.0
max_fe = 0.0
for f in range(coords_all.shape[0]):
    xyz = coords_all[f]
    mx_nm = 0.0
    mx_fe = 0.0
    for b in pw.bonds:
        a1, a2 = b.atom1, b.atom2
        d = math.dist(tuple(xyz[a1.idx]), tuple(xyz[a2.idx]))
        if a1.name.upper() == "FE" or a2.name.upper() == "FE":
            mx_fe = max(mx_fe, d)
        else:
            mx_nm = max(mx_nm, d)
    max_nonmetal = max(max_nonmetal, mx_nm)
    max_fe = max(max_fe, mx_fe)
    assert mx_nm < 2.6, f"Frame {f} abnormal non-metal bond {mx_nm:.3f} A"
    if mx_fe > 0:
        assert mx_fe < 3.2, f"Frame {f} abnormal Fe coordination bond {mx_fe:.3f} A"
print(f"NC_OK frames={coords_all.shape[0]} max_nonmetal_bond={max_nonmetal:.3f} max_Fe_coord_bond={max_fe:.3f}")
"""
    rc = subprocess.run([sys.executable, "-c", chk_code], cwd=work, env=env, capture_output=True, text=True)
    if rc.returncode != 0:
        raise RuntimeError("Geometry verification failed: " + rc.stdout + rc.stderr)
    print(rc.stdout.strip(), flush=True)
    nc_lines = [ln.strip() for ln in rc.stdout.splitlines() if ln.strip().startswith("NC_OK")]
    assert nc_lines, "NC_OK line missing from geometry verification output"
    nc_check_str = nc_lines[-1]

    import scipy.io
    with scipy.io.netcdf_file(os.path.join(work, "dry.nc"), "r", mmap=False) as _nc:
        n_dry_frames = int(_nc.variables["coordinates"].data.shape[0])
    if n_dry_frames < 5:
        raise RuntimeError(f"Too few frames in dry.nc: {n_dry_frames}")

    mmgbsa_in = f"""MMGBSA for monocrotaline complexes
&general
   startframe=1, endframe={n_dry_frames}, interval=1,
   verbose=2, keep_files=0, use_sander=1,
/
&gb
   igb=8, saltcon=0.150,
/
"""
    with open(os.path.join(work, "mmgbsa.in"), "w") as f:
        f.write(mmgbsa_in)

    t0 = time.time()
    mmpbsa = find_exe("MMPBSA.py")
    r3 = subprocess.run([mmpbsa, "-O", "-i", "mmgbsa.in", "-o", "FINAL_RESULTS_MMPBSA.dat", "-eo", "perframe.csv",
                         "-cp", "complex_dry.prmtop", "-rp", "receptor_dry.prmtop", "-lp", "ligand_dry.prmtop",
                         "-y", "dry.nc"],
                        cwd=work, env=env, capture_output=True, text=True)
    dt_wall = time.time() - t0
    if r3.returncode != 0:
        raise RuntimeError("MMPBSA.py failed: " + (r3.stdout + r3.stderr)[-1000:])

    for fn in ("FINAL_RESULTS_MMPBSA.dat", "perframe.csv", "mmgbsa.in"):
        shutil.copy2(os.path.join(work, fn), os.path.join(out_dir, fn))

    perframe_stats = summarize_perframe(os.path.join(out_dir, "perframe.csv"),
                                        os.path.join(out_dir, "FINAL_RESULTS_MMPBSA.dat"))
    assert "DELTA TOTAL_avg" in perframe_stats, "DELTA TOTAL not found in MMPBSA per-frame output"
    summary = {
        "sys_name": args.sys_name or os.path.basename(os.path.normpath(run_dir)),
        "wall_time_min": round(dt_wall / 60.0, 2),
        "n_frames": n_dry_frames,
        "prod_ns": prod_ns,
        "window_lo_ns": round(t_lo_ps / 1000.0, 3),
        "window_hi_ns": round(t_hi_ps / 1000.0, 3),
    }
    summary.update(perframe_stats)
    summary["nc_frames_check"] = nc_check_str
    with open(os.path.join(out_dir, "MMGBSA_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("MM/GBSA completed ->", out_dir)
    print(json.dumps({"n_frames": n_dry_frames, "DELTA TOTAL_avg": summary["DELTA TOTAL_avg"],
                      "DELTA TOTAL_sd": summary["DELTA TOTAL_sd"]}))


if __name__ == "__main__":
    main()
