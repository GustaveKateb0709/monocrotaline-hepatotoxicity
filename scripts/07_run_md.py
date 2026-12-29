#!/usr/bin/env python3
"""Run EM -> NVT -> NPT -> Production MD for one system with checkpoint auto-resume.
Usage: python 07_run_md.py <sys_top_dir> <md_out_dir> [prod_ns=100] [dt_ps=0.004]"""
import os, sys, subprocess, time, json, shutil

E = os.environ.get("AMBERHOME") or os.environ.get("GMX_HOME") or sys.prefix
env = dict(os.environ)
env["AMBERHOME"] = E
env["PATH"] = f"{E}/bin:" + env.get("PATH", "")
GMX = os.path.join(E, "bin", "gmx") if os.path.exists(os.path.join(E, "bin", "gmx")) else "gmx"

sys_dir, out_dir = sys.argv[1], sys.argv[2]
prod_ns = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
dt_val = float(sys.argv[4]) if len(sys.argv) > 4 else 0.004
os.makedirs(out_dir, exist_ok=True)

top_src = os.path.join(sys_dir, "complex.top")
gro_src = os.path.join(sys_dir, "complex.gro")

# Write index.ndx with SOLUTE and SOLVENT groups (from complex.gro residue names)
res_lines = []
for l in open(gro_src):
    if l.strip().startswith("END"): break
    # GRO title is line 0, count line 1
    pass
glines = open(gro_src).read().splitlines()
n_gro = int(glines[1].strip())
solute_idx, solvent_idx = [], []
AA3 = set("ALA ARG ASN ASP CYS CYX CYM GLN GLU GLY HIS HID HIE HIP ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
for i in range(n_gro):
    l = glines[2+i]
    rname = l[5:10].strip()
    idx = i + 1
    if rname in AA3 or rname == "LIG":
        solute_idx.append(idx)
    else:
        solvent_idx.append(idx)

def write_group(f, name, idxs):
    f.write(f"[ {name} ]\n")
    for i in range(0, len(idxs), 15):
        f.write(" ".join(str(x) for x in idxs[i:i+15]) + "\n")

ndx_path = os.path.join(out_dir, "index.ndx")
with open(ndx_path, "w") as f:
    write_group(f, "SOLUTE", solute_idx)
    write_group(f, "SOLVENT", solvent_idx)

common_cut = """
cutoff-scheme            = Verlet
coulombtype              = PME
pme-order                = 4
fourierspacing           = 0.16
rcoulomb                 = 1.0
rvdw                     = 1.0
verlet-buffer-tolerance  = 0.005
pbc                      = xyz
"""

em_mdp = f"""integrator               = steep
emtol                    = 1000.0
emstep                   = 0.01
nsteps                   = 50000
nstlist                  = 10
constraints              = none
{common_cut}
"""

nvt_steps = int(round(100.0 / dt_val))
nvt_mdp = f"""integrator               = md
dt                       = {dt_val}
nsteps                   = {nvt_steps}
continuation             = no
gen-vel                  = yes
gen-temp                 = 300
gen-seed                 = 42
constraints              = all-bonds
constraint-algorithm     = LINCS
lincs-order              = 4
lincs-iter               = 1
tcoupl                   = V-rescale
tc-grps                  = SOLUTE SOLVENT
tau-t                    = 0.1 0.1
ref-t                    = 300 300
pcoupl                   = no
refcoord-scaling         = com
define                   = -DPOSRES
nstxout-compressed       = {int(round(10.0 / dt_val))}
nstenergy                = {int(round(2.0 / dt_val))}
nstlog                   = {int(round(2.0 / dt_val))}
nstlist                  = 10
{common_cut}
"""

npt_steps = int(round(150.0 / dt_val))
npt_mdp = f"""integrator               = md
dt                       = {dt_val}
nsteps                   = {npt_steps}
continuation             = yes
gen-vel                  = no
constraints              = all-bonds
constraint-algorithm     = LINCS
lincs-order              = 4
lincs-iter               = 1
tcoupl                   = V-rescale
tc-grps                  = SOLUTE SOLVENT
tau-t                    = 0.1 0.1
ref-t                    = 300 300
pcoupl                   = C-rescale
tau-p                    = 5.0
ref-p                    = 1.0
compressibility          = 4.5e-5
pcoupltype               = isotropic
refcoord-scaling         = com
define                   = -DPOSRES
nstxout-compressed       = {int(round(10.0 / dt_val))}
nstenergy                = {int(round(2.0 / dt_val))}
nstlog                   = {int(round(2.0 / dt_val))}
nstlist                  = 10
{common_cut}
"""

nsteps_prod = int(round(prod_ns * 1000.0 / dt_val))
md_mdp = f"""integrator               = md
dt                       = {dt_val}
nsteps                   = {nsteps_prod}
continuation             = yes
gen-vel                  = no
constraints              = all-bonds
constraint-algorithm     = LINCS
lincs-order              = 4
lincs-iter               = 1
tcoupl                   = V-rescale
tc-grps                  = SOLUTE SOLVENT
tau-t                    = 0.1 0.1
ref-t                    = 300 300
pcoupl                   = Parrinello-Rahman
tau-p                    = 2.0
ref-p                    = 1.0
compressibility          = 4.5e-5
pcoupltype               = isotropic
define                   =
nstxout-compressed       = {int(round(20.0 / dt_val))}
nstenergy                = {int(round(10.0 / dt_val))}
nstlog                   = {int(round(10.0 / dt_val))}
nstlist                  = 10
{common_cut}
"""

for name, txt in [("em.mdp", em_mdp), ("nvt.mdp", nvt_mdp), ("npt.mdp", npt_mdp), ("md.mdp", md_mdp)]:
    open(os.path.join(out_dir, name), "w").write(txt)

def run_cmd(cmd, logname):
    lp = os.path.join(out_dir, logname)
    with open(lp, "w") as lf:
        t0 = time.time()
        p = subprocess.run(cmd, cwd=out_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
    return p.returncode, dt

def checkpoint_or_exists(cpt_name, gro_name, log_name):
    cp = os.path.join(out_dir, cpt_name)
    gp = os.path.join(out_dir, gro_name)
    lg = os.path.join(out_dir, log_name)
    mdp_p = os.path.join(out_dir, cpt_name.replace(".cpt", ".mdp"))
    dt_ok = True
    if os.path.exists(mdp_p) and cpt_name.startswith(("nvt", "npt")):
        dt_ok = ("0.004" in open(mdp_p).read()) and ("all-bonds" in open(mdp_p).read()) and ("refcoord-scaling" in open(mdp_p).read())
    if os.path.exists(cp) and os.path.exists(gp) and dt_ok:
        txt = open(lg, errors="ignore").read() if os.path.exists(lg) else ""
        if "Finished mdrun" in txt:
            return True
    return False

# Stage 1: EM
em_done = checkpoint_or_exists("em.cpt", "em.gro", "em.log")
if not em_done:
    rc, dt = run_cmd([GMX, "grompp", "-f", "em.mdp", "-c", gro_src, "-r", gro_src, "-p", top_src, "-n", ndx_path, "-o", "em.tpr", "-maxwarn", "5"], "grompp_em.log")
    assert rc == 0, f"grompp em failed, see {out_dir}/grompp_em.log"
    rc, dt = run_cmd([GMX, "mdrun", "-deffnm", "em", "-ntmpi", os.environ.get("MD_NTMPI", "1"), "-ntomp", os.environ.get("MD_NTOMP", "4"), "-pin", "off"], "mdrun_em.log")
    assert rc == 0, f"mdrun em failed, see {out_dir}/mdrun_em.log"
    print(f"[{sys_dir}] EM done in {dt:.1f}s", flush=True)

# Stage 2: NVT (with automatic gentle 1 fs pre-equilibration fallback on LINCS instability)
def run_gentle_prerun(tag, from_gro, from_cpt, use_npt):
    if use_npt:
        mdp = npt_mdp.replace("dt                       = 0.004", "dt                       = 0.001").replace("nsteps                   = 37500", "nsteps                   = 50000").replace("tau-p                    = 5.0", "tau-p                    = 10.0")
        # also handle dt line generically
        lines = []
        for ln in mdp.splitlines():
            if ln.strip().startswith("dt"): ln = "dt                       = 0.001"
            if ln.strip().startswith("nsteps"): ln = "nsteps                   = 50000"
            lines.append(ln)
        mdp = "\n".join(lines) + "\n"
        mname, stem = f"{tag}.mdp", tag
    else:
        lines = []
        for ln in nvt_mdp.splitlines():
            if ln.strip().startswith("dt"): ln = "dt                       = 0.001"
            if ln.strip().startswith("nsteps"): ln = "nsteps                   = 50000"
            if ln.strip().startswith("continuation"): ln = "continuation             = yes"
            if ln.strip().startswith("gen-vel"): ln = "gen-vel                  = no"
            lines.append(ln)
        mdp = "\n".join(lines) + "\n"
        mname, stem = f"{tag}.mdp", tag
    open(os.path.join(out_dir, mname), "w").write(mdp)
    args = [GMX, "grompp", "-f", mname, "-c", from_gro, "-r", from_gro, "-p", top_src, "-n", ndx_path, "-o", f"{stem}.tpr", "-maxwarn", "8"]
    if from_cpt and os.path.exists(os.path.join(out_dir, from_cpt)):
        args += ["-t", from_cpt]
    rc, _ = run_cmd(args, f"grompp_{tag}.log")
    if rc != 0:
        return False
    rc, _ = run_cmd([GMX, "mdrun", "-deffnm", stem, "-ntmpi", os.environ.get("MD_NTMPI", "1"), "-ntomp", os.environ.get("MD_NTOMP", "4"), "-pin", "off"], f"mdrun_{tag}.log")
    return rc == 0 and "Finished mdrun" in open(os.path.join(out_dir, f"{stem}.log"), errors="ignore").read()

if not checkpoint_or_exists("nvt.cpt", "nvt.gro", "nvt.log"):
    # archive partial failed nvt files if present without Finished mdrun
    if os.path.exists(os.path.join(out_dir, "nvt.log")) and "Finished mdrun" not in open(os.path.join(out_dir, "nvt.log"), errors="ignore").read():
        for fn in ("nvt.cpt", "nvt.gro", "nvt.log", "nvt.xtc", "nvt.edr", "nvt.cpt.prev"):
            fp = os.path.join(out_dir, fn)
            if os.path.exists(fp): os.rename(fp, fp + ".failed_old")
    rc, dt = run_cmd([GMX, "grompp", "-f", "nvt.mdp", "-c", "em.gro", "-r", "em.gro", "-p", top_src, "-n", ndx_path, "-o", "nvt.tpr", "-maxwarn", "5"], "grompp_nvt.log")
    assert rc == 0, f"grompp nvt failed"
    rc, dt = run_cmd([GMX, "mdrun", "-deffnm", "nvt", "-ntmpi", os.environ.get("MD_NTMPI", "1"), "-ntomp", os.environ.get("MD_NTOMP", "4"), "-pin", "off"], "mdrun_nvt.log")
    if rc != 0 or "Finished mdrun" not in open(os.path.join(out_dir, "nvt.log"), errors="ignore").read():
        print(f"[{sys_dir}] Standard NVT failed; running 50 ps gentle 1 fs pre-NVT...", flush=True)
        ok_g = run_gentle_prerun("nvtg", "em.gro", None, use_npt=False)
        assert ok_g, f"Gentle pre-NVT failed for {sys_dir}; see logs in {out_dir}"
        for fn in ("nvt.cpt", "nvt.gro", "nvt.log", "nvt.xtc", "nvt.edr", "nvt.cpt.prev"):
            fp = os.path.join(out_dir, fn)
            if os.path.exists(fp): os.rename(fp, fp + ".failed_after_nvtg")
        # run main NVT continuing from nvtg (continuation=yes via temporary mdp override without touching nvt.mdp checkpoint_or_exists check)
        nvt_cont = nvt_mdp.replace("continuation             = no", "continuation             = yes").replace("gen-vel                  = yes", "gen-vel                  = no")
        open(os.path.join(out_dir, "nvt_cont.mdp"), "w").write(nvt_cont)
        rc, _ = run_cmd([GMX, "grompp", "-f", "nvt_cont.mdp", "-c", "nvtg.gro", "-r", "nvtg.gro", "-t", "nvtg.cpt", "-p", top_src, "-n", ndx_path, "-o", "nvt.tpr", "-maxwarn", "5"], "grompp_nvt.log")
        assert rc == 0, "grompp nvt after gentle failed"
        rc, dt = run_cmd([GMX, "mdrun", "-deffnm", "nvt", "-ntmpi", os.environ.get("MD_NTMPI", "1"), "-ntomp", os.environ.get("MD_NTOMP", "4"), "-pin", "off"], "mdrun_nvt.log")
        # restore nvt.mdp with 0.004 already intact; checkpoint_or_exists checks nvt.mdp which is original 0.004
    assert rc == 0 and os.path.exists(os.path.join(out_dir, "nvt.gro")), f"mdrun nvt failed"
    print(f"[{sys_dir}] NVT done in {dt:.1f}s", flush=True)

# Stage 3: NPT (with automatic gentle 1 fs pre-NPT fallback on pressure/LINCS crash)
if not checkpoint_or_exists("npt.cpt", "npt.gro", "npt.log"):
    for fn in ("npt.cpt", "npt.gro", "npt.log", "npt.xtc", "npt.edr", "npt.cpt.prev"):
        fp = os.path.join(out_dir, fn)
        if os.path.exists(fp): os.rename(fp, fp + ".failed_old")
    rc, dt = run_cmd([GMX, "grompp", "-f", "npt.mdp", "-c", "nvt.gro", "-r", "nvt.gro", "-t", "nvt.cpt", "-p", top_src, "-n", ndx_path, "-o", "npt.tpr", "-maxwarn", "5"], "grompp_npt.log")
    assert rc == 0, f"grompp npt failed"
    rc, dt = run_cmd([GMX, "mdrun", "-deffnm", "npt", "-ntmpi", os.environ.get("MD_NTMPI", "1"), "-ntomp", os.environ.get("MD_NTOMP", "4"), "-pin", "off"], "mdrun_npt.log")
    if rc != 0 or "Finished mdrun" not in open(os.path.join(out_dir, "npt.log"), errors="ignore").read():
        print(f"[{sys_dir}] Standard NPT failed; running 50 ps gentle 1 fs pre-NPT...", flush=True)
        ok_g = run_gentle_prerun("nptg", "nvt.gro", "nvt.cpt", use_npt=True)
        assert ok_g, f"Gentle pre-NPT failed for {sys_dir}; see logs in {out_dir}"
        for fn in ("npt.cpt", "npt.gro", "npt.log", "npt.xtc", "npt.edr", "npt.cpt.prev"):
            fp = os.path.join(out_dir, fn)
            if os.path.exists(fp): os.rename(fp, fp + ".failed_after_nptg")
        rc, _ = run_cmd([GMX, "grompp", "-f", "npt.mdp", "-c", "nptg.gro", "-r", "nptg.gro", "-t", "nptg.cpt", "-p", top_src, "-n", ndx_path, "-o", "npt.tpr", "-maxwarn", "5"], "grompp_npt.log")
        assert rc == 0, "grompp npt after gentle failed"
        rc, dt = run_cmd([GMX, "mdrun", "-deffnm", "npt", "-ntmpi", os.environ.get("MD_NTMPI", "1"), "-ntomp", os.environ.get("MD_NTOMP", "4"), "-pin", "off"], "mdrun_npt.log")
    assert rc == 0 and os.path.exists(os.path.join(out_dir, "npt.gro")), f"mdrun npt failed"
    print(f"[{sys_dir}] NPT done in {dt:.1f}s", flush=True)

# Stage 4: Production MD (auto-resume on crash with checkpoint)
t0 = time.time()
attempt = 0
while True:
    attempt += 1
    log_done = os.path.join(out_dir, "md.log")
    if os.path.exists(log_done) and "Finished mdrun" in open(log_done, errors="ignore").read():
        break
    cpt = os.path.join(out_dir, "md.cpt")
    if os.path.exists(cpt):
        rc, dt = run_cmd([GMX, "mdrun", "-deffnm", "md", "-cpi", "md.cpt", "-append", "-ntmpi", os.environ.get("MD_NTMPI", "1"), "-ntomp", os.environ.get("MD_NTOMP", "4"), "-pin", "off"], f"mdrun_md_resume{attempt}.log")
    else:
        rc, dt = run_cmd([GMX, "grompp", "-f", "md.mdp", "-c", "npt.gro", "-r", "npt.gro", "-t", "npt.cpt", "-p", top_src, "-n", ndx_path, "-o", "md.tpr", "-maxwarn", "5"], "grompp_md.log")
        if rc != 0:
            raise RuntimeError("grompp md failed")
        rc, dt = run_cmd([GMX, "mdrun", "-deffnm", "md", "-ntmpi", os.environ.get("MD_NTMPI", "1"), "-ntomp", os.environ.get("MD_NTOMP", "4"), "-pin", "off"], "mdrun_md.log")
    if rc == 0:
        # check if Finished mdrun present; if mdrun completed partial (e.g. nsteps modified) loop handles
        if os.path.exists(log_done) and "Finished mdrun" in open(log_done, errors="ignore").read():
            break
    if attempt > 10:
        raise RuntimeError("Production mdrun failed repeatedly (>10 attempts)")

total_t = time.time() - t0
ns_day = prod_ns / (total_t / 86400.0)
info = {"sys_dir": sys_dir, "dt_ps": dt_val, "prod_ns": prod_ns, "wall_time_s": total_t, "wall_hours": total_t/3600.0, "ns_per_day": ns_day, "attempts": attempt}
json.dump(info, open(os.path.join(out_dir, "production_summary.json"), "w"), indent=2)
print(f"[{sys_dir}] PRODUCTION COMPLETED: {prod_ns} ns in {total_t/3600:.2f} h ({ns_day:.1f} ns/day)", flush=True)
