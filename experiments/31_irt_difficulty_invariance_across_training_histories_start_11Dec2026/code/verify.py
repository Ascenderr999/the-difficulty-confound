"""Recompute the primary-checkpoint G2 (pairs) and G3 (groups) from the saved response matrices and
compare with the saved results to 1e-9; check the sha256 of every artifact against ARTIFACT_SHA256.json.
Usage (experiment folder layout: data/matrices, results/e1, ARTIFACT_SHA256.json):  python3 code/verify.py EXPERIMENT_DIR
Usage (working layout: matrices, results):  python3 code/verify.py E1DIR --flat [--write-sha OUT.json]"""
import sys, os, json, glob, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_checkpoints as E
import gates as G


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[pre + k] = float(v)
    return out


def cmp(a, b, tag, bad):
    fa, fb = flat(a), flat(b)
    for k in fa:
        if k not in fb or not (abs(fa[k] - fb[k]) <= 1e-9 or (np.isnan(fa[k]) and np.isnan(fb[k]))):
            bad.append((tag, k, fa[k], fb.get(k)))


def main(top, write=None, flat=False):
    bad, n = [], 0
    out = top if flat else os.path.join(top, "data")
    res = os.path.join(top, "results") if flat else os.path.join(top, "results", "e1")
    files = sorted(glob.glob(os.path.join(out, "matrices", "*.npz"))) + sorted(glob.glob(os.path.join(res, "*.json")))
    shas = {os.path.relpath(p, top): sha(p) for p in files}
    for dsn, d in E.DS.items():
        ck = d["primary"]
        p = os.path.join(res, f"{dsn}_c{ck}_g0-4.json")
        if os.path.exists(p):
            r = json.load(open(p))
            g1, st = E.load_group(out, dsn, d["mix"][0], ck)
            g2, _ = E.load_group(out, dsn, d["mix"][4], ck)
            cmp(json.loads(json.dumps(G.g2(g1, g2, st), default=E.j)), r["G2"], f"{dsn}.G2", bad); n += 1
        p = os.path.join(res, f"{dsn}_c{ck}_groups.json")
        if os.path.exists(p):
            r = json.load(open(p))
            gs = [E.load_group(out, dsn, m, ck)[0] for m in d["mix"]]
            st = E.load_group(out, dsn, d["mix"][0], ck)[1]
            cmp(json.loads(json.dumps(G.g3(gs, st), default=E.j)), r["G3"], f"{dsn}.G3", bad); n += 1
    print("recomputed", n, "results; mismatches:", len(bad))
    for b in bad[:20]:
        print(b)
    if write:
        json.dump(shas, open(write, "w"), indent=1, sort_keys=True)
        print("wrote", write, len(shas), "files")
    elif os.path.exists(os.path.join(top, "ARTIFACT_SHA256.json")):
        ref = json.load(open(os.path.join(top, "ARTIFACT_SHA256.json")))
        allsha = {}
        for root, _, fs in os.walk(top):
            for f in fs:
                p = os.path.join(root, f)
                allsha[os.path.relpath(p, top)] = sha(p)
        diff = [k for k in ref if allsha.get(k) != ref[k]]
        print("artifacts listed:", len(ref), "sha256 differences:", len(diff), diff[:5])
        bad = bad + [("sha", k) for k in diff]
    return 1 if bad else 0


if __name__ == "__main__":
    w = sys.argv[sys.argv.index("--write-sha") + 1] if "--write-sha" in sys.argv else None
    sys.exit(main(sys.argv[1], w, "--flat" in sys.argv))
