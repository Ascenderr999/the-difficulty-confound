"""Run E2 (Experiment 31) in chunks, resumable. Usage: python3 run_e2.py OUTDIR WORKERS HOURS [tier_max]
Each chunk = 25 replicates of one cell; results are appended to OUTDIR/<cell>.jsonl. Chunks are ordered by tier, then by
chunk index (so a cut leaves every cell in a tier with a similar number of replicates)."""
import itertools, json, os, sys, time
import multiprocessing as mp
import numpy as np

CH = 25


def cells():
    out = []   # (name, tier, kind, cell, reps)
    from sim import make_cell
    def add(name, tier, reps, kind="main", **kw):
        out.append(dict(name=name, tier=tier, reps=reps, kind=kind, cell=make_cell(**kw) if kind == "main" else kw))
    # tier 0: no-effect calibration (gamma 0, no impact), 1000 reps
    for n in (20, 40, 80, 160):
        for ak in ("equal", "lognormal"):
            add(f"null_n{n}_{ak}_sd1.5_s0.5", 0, 1000, n=n, a_kind=ak, sd_c=1.5, sigE=0.5, gamma=0.0)
    # tier 1: reference power cells (min detectable gap) and QA cells
    for n in (20, 40, 80, 160):
        for g in (0.5, 1.0, 2.0):
            add(f"ref_g{g}_n{n}_equal_sd1.5_s0.5", 0, 200, n=n, gamma=g, a_kind="equal", sd_c=1.5, sigE=0.5)
    for n in (40, 80):
        add(f"impact_m0.5_n{n}", 1, 200, n=n, gamma=0.0, a_kind="lognormal", sd_c=1.5, sigE=0.5, theta_mu=(0.0, 0.5))
        add(f"impact_m1.5_n{n}", 1, 200, n=n, gamma=0.0, a_kind="lognormal", sd_c=1.5, sigE=0.5, theta_mu=(0.0, 1.5))
        add(f"impact_sd1.5_n{n}", 1, 200, n=n, gamma=0.0, a_kind="lognormal", sd_c=1.5, sigE=0.5, theta_sd=(1.0, 1.5))
        add(f"impact_m1.5_sd1.5_equala_n{n}", 1, 200, n=n, gamma=0.0, a_kind="equal", sd_c=1.5, sigE=0.5, theta_mu=(0.0, 1.5), theta_sd=(1.0, 1.5))
    for g in (0.0, 1.0):
        add(f"asym_mu0.3_1.0_g{g}", 1, 1000 if g == 0.0 else 200, n=40, gamma=g, mu=(0.3, 1.0), a_kind="equal", sd_c=1.5, sigE=0.5)
        add(f"common_z_g{g}", 1, 1000 if g == 0.0 else 200, n=40, gamma=g, mu=(1.0, 1.0), sigE=0.0, a_kind="equal", sd_c=1.5)
        add(f"unbal4_g{g}", 1, 1000 if g == 0.0 else 200, n=40, gamma=g, strata=(400, 300, 200, 100), a_kind="equal", sd_c=1.5, sigE=0.5)
        for rho in (0.4, 0.8):
            add(f"cluster_rho{rho}_g{g}", 1, 200, n=40, gamma=g, rho=rho, a_kind="equal", sd_c=1.5, sigE=0.5)
    add("itemdif_eta0.5_g1", 1, 200, n=40, gamma=1.0, eta_sd=0.5, a_kind="equal", sd_c=1.5, sigE=0.5)
    add("itemdif_eta0.5_g0", 1, 200, n=40, gamma=0.0, eta_sd=0.5, a_kind="equal", sd_c=1.5, sigE=0.5)
    # Andersen-type (expensive): two cells
    add("andersen_null_n40", 1, 200, n=40, gamma=0.0, a_kind="equal", sd_c=1.5, sigE=0.5, andersen=True)
    add("andersen_g1_n40", 1, 200, n=40, gamma=1.0, a_kind="equal", sd_c=1.5, sigE=0.5, andersen=True)
    # G7 family cells
    for sizes in ((6,) * 5, (8,) * 6, (15,) * 5, (6, 8, 15, 6, 8, 15, 6, 8)):
        for rho in (0.0, 0.4, 0.8):
            add(f"g7_{'-'.join(map(str, sizes))}_rho{rho}", 1, 200, kind="g7", fam_sizes=sizes, J=1000, sd_c=1.0, rho=rho)
    # tier 2: the rest of the main grid, 200 reps (gamma 0 cells here are no-effect: 1000 reps requested, run last)
    seen = {c["name"] for c in out}
    for g in (0.0, 0.5, 1.0, 2.0):
        for sE in (0.0, 0.5, 1.0):
            for n in (20, 40, 80, 160):
                for ak in ("equal", "lognormal"):
                    for sd in (0.5, 1.5):
                        name = f"grid_g{g}_s{sE}_n{n}_{ak}_sd{sd}"
                        if f"null_n{n}_{ak}_sd1.5_s0.5" == name or (g == 0.0 and sE == 0.5 and sd == 1.5):
                            continue
                        if g > 0 and sE == 0.5 and sd == 1.5 and ak == "equal" and g in (0.5, 1.0, 2.0):
                            continue
                        add(name, 2 if g > 0 else 3, 200 if g > 0 else 1000, n=n, gamma=g, sigE=sE, a_kind=ak, sd_c=sd)
    for i, c in enumerate(out):
        c["idx"] = i
    return out


def work(args):
    c, start, outdir = args
    import sim
    res = []
    for seed in range(start, start + min(CH, c["reps"] - start)):
        t = time.time()
        if c["kind"] == "g7":
            r = sim.g7_replicate(c["cell"], seed, cell_idx=c["idx"])
        else:
            r = sim.one_replicate(c["cell"], seed, cell_idx=c["idx"], do_dif=True)
        r["seed"] = seed
        r["secs"] = round(time.time() - t, 2)
        res.append(r)
    with open(os.path.join(outdir, c["name"] + ".jsonl"), "a") as f:
        for r in res:
            f.write(json.dumps(r, default=float) + "\n")
    return c["name"], start


if __name__ == "__main__":
    outdir, workers, hours = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    tmax = int(sys.argv[4]) if len(sys.argv) > 4 else 9
    os.makedirs(outdir, exist_ok=True)
    cl = cells()
    json.dump([{k: v for k, v in c.items()} for c in cl], open(os.path.join(outdir, "_cells.json"), "w"), default=list, indent=0)
    done = {}
    for c in cl:
        p = os.path.join(outdir, c["name"] + ".jsonl")
        done[c["name"]] = {json.loads(l)["seed"] for l in open(p)} if os.path.exists(p) else set()
    tasks = []
    for tier in range(0, tmax + 1):
        tc = [c for c in cl if c["tier"] == tier]
        for chunk in range(0, 1000 // CH):
            for c in tc:
                s = chunk * CH
                if s < c["reps"] and s not in done[c["name"]]:
                    tasks.append((c, s, outdir))
    t0 = time.time()
    deadline = t0 + hours * 3600
    print("tasks", len(tasks), flush=True)

    def gen():
        for t in tasks:
            if time.time() > deadline:
                return
            yield t
    with mp.get_context("fork").Pool(workers, maxtasksperchild=20) as pool:
        for k, (name, s) in enumerate(pool.imap_unordered(work, gen())):
            if k % 20 == 0:
                print(k, name, s, round((time.time() - t0) / 60, 1), "min", flush=True)
    print("finished", round((time.time() - t0) / 3600, 2), "h", flush=True)
