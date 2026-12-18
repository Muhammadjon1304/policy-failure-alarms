"""Evaluation: conformal thresholds, sFAR / TPR / AUROC, bootstrap CIs, per-family,
leave-one-family-out (LOFO) and 'same shift, different harm'.

Any detector can be evaluated as long as it writes one npz per episode with
  d : (Q,) per-query score (higher = more alarming)
  t : (Q,) env step of each query
into <scores>/<policy>/<method>/<ep_id>.npz  (FIPER / FAIL-Detect outputs included).

  python -m fa.evaluate --rollouts runs/rollouts --scores runs/scores \
     --policies oft_wrist oft_nowrist --methods cf_drift dino_knn dino_maha \
     --windows 1 3 5 --val_tasks 0 1 --out runs/eval
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

# ------------------------------------------------------------------ core math


def windowed(d: np.ndarray, w: int) -> np.ndarray:
    """D_t = mean of the last w per-query scores (fewer at the start)."""
    if w <= 1 or len(d) == 0:
        return d.astype(float)
    c = np.cumsum(np.insert(d.astype(float), 0, 0.0))
    idx = np.arange(1, len(d) + 1)
    lo = np.maximum(idx - w, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def conformal_threshold(calib_scores: np.ndarray, alpha: float) -> float:
    """Split-conformal: P(new clean success flagged) <= alpha under exchangeability."""
    n = len(calib_scores)
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(np.sort(calib_scores)[k - 1])


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) with ties counted 1/2 (Mann-Whitney)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks for ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def compute_metrics(E: dict, lam: float) -> dict:
    """E: dict of arrays over TEST episodes: S, success(bool), shifted(bool), first_alarm_t, n_steps."""
    flag = E["S"] > lam
    cs = (~E["shifted"]) & E["success"]
    ss = E["shifted"] & E["success"]
    sf = E["shifted"] & ~E["success"]
    af = ~E["success"]
    lead = (E["n_steps"] - E["first_alarm_t"])[flag & af]
    return {
        "clean_FAR": _rate(flag, cs),
        "sFAR": _rate(flag, ss),
        "TPR_shift": _rate(flag, sf),
        "TPR_all": _rate(flag, af),
        "AUROC_shift": auroc(E["S"][sf], E["S"][ss]),
        "lead_median": float(np.median(lead)) if len(lead) else float("nan"),
        "n_shift_succ": int(ss.sum()),
        "n_shift_fail": int(sf.sum()),
        "n_clean_succ": int(cs.sum()),
    }


def _rate(flag, mask):
    return float(flag[mask].mean()) if mask.any() else float("nan")


# ---------------------------------------------------------------- data loading


def load_results(rollouts, policy):
    recs = {}
    for fp in sorted(glob.glob(os.path.join(rollouts, policy, "results_shard*.jsonl"))):
        for line in open(fp):
            r = json.loads(line)
            if r.get("error") is None and r.get("success") is not None:
                recs[r["ep_id"]] = r
    return recs


def load_method(scores, policy, method, recs, w):
    """Returns per-episode dict: S (episode score), D (windowed seq), t, n_steps."""
    out = {}
    for ep_id, r in recs.items():
        fp = os.path.join(scores, policy, method, f"{ep_id}.npz")
        if not os.path.exists(fp):
            continue
        z = np.load(fp)
        D = windowed(z["d"], w)
        out[ep_id] = dict(S=float(D.max()) if len(D) else 0.0, D=D, t=z["t"], n_steps=r["n_steps"])
    return out


def build_arrays(recs, sc, ids, lam=None):
    S = np.array([sc[i]["S"] for i in ids])
    E = dict(
        S=S,
        success=np.array([recs[i]["success"] for i in ids], bool),
        shifted=np.array([recs[i]["kind"] == "plus" for i in ids], bool),
        n_steps=np.array([sc[i]["n_steps"] for i in ids], float),
        family=np.array([recs[i]["family"] for i in ids]),
        task=np.array([recs[i]["task_idx"] for i in ids]),
    )
    if lam is not None:
        fa = []
        for i in ids:
            hit = np.where(sc[i]["D"] > lam)[0]
            fa.append(sc[i]["t"][hit[0]] if len(hit) else np.nan)
        E["first_alarm_t"] = np.array(fa, float)
    return E


def subset(E, mask):
    return {k: v[mask] for k, v in E.items()}


# ------------------------------------------------------------------ analyses


def evaluate_config(recs, sc, alpha, test_tasks, B=0, rng=None, families=None):
    ids = [i for i in recs if i in sc]
    calib = [i for i in ids if recs[i]["split"] == "calib" and recs[i]["success"]]
    test = [i for i in ids if recs[i]["split"] == "test" and recs[i]["task_idx"] in test_tasks]
    if families is not None:
        test = [i for i in test if recs[i]["family"] in families or recs[i]["kind"] == "clean"]
    cal_S = np.array([sc[i]["S"] for i in calib])
    lam = conformal_threshold(cal_S, alpha)
    E = build_arrays(recs, sc, test, lam)
    res = compute_metrics(E, lam)
    res["lambda"] = lam
    res["n_calib"] = len(calib)
    boots = []
    if B:
        for _ in range(B):
            cb = cal_S[rng.integers(0, len(cal_S), len(cal_S))]
            lb = conformal_threshold(cb, alpha)
            ti = rng.integers(0, len(test), len(test))
            Eb = subset(E, ti)
            Eb = dict(Eb)
            # first-alarm time depends on lambda; recompute cheaply only for lead time (skip in bootstrap)
            Eb["first_alarm_t"] = np.zeros(len(ti))
            boots.append(compute_metrics(Eb, lb))
    return res, boots, E, lam


def ci(boots, key):
    v = np.array([b[key] for b in boots], float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def fmt(x, lo=None, hi=None, pct=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = 100 if pct else 1
    if lo is None:
        return f"{x * s:.1f}"
    return f"{x * s:.1f} [{lo * s:.1f}, {hi * s:.1f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rollouts", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--windows", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--val_tasks", nargs="*", type=int, default=[0, 1],
                   help="tasks used ONLY for choosing hyperparameters (window, tau variant)")
    p.add_argument("--n_tasks", type=int, default=10)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--reference", default="dino_knn", help="baseline for paired differences")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    test_tasks = set(range(a.n_tasks)) - set(a.val_tasks)
    val_tasks = set(a.val_tasks)
    md, summary = [], {}

    for pol in a.policies:
        recs = load_results(a.rollouts, pol)
        if not recs:
            print(f"no results for {pol}")
            continue
        md.append(f"\n## Policy `{pol}`\n")

        # -- success table (Table II of the paper)
        # (test split, reported tasks only: validation tasks are never reported)
        succ = defaultdict(list)
        for r in recs.values():
            if r["split"] == "test" and r["task_idx"] in test_tasks:
                succ[r["family"]].append(r["success"])
        md.append(f"Success on test episodes of tasks {sorted(test_tasks)}\n")
        md.append("| family | episodes | success % |\n|---|---|---|")
        for fam in sorted(succ):
            md.append(f"| {fam} | {len(succ[fam])} | {100 * np.mean(succ[fam]):.1f} |")
        summary.setdefault("_success", {})[pol] = {fam: [len(v), float(np.mean(v))] for fam, v in succ.items()}

        # -- choose window per method on VALIDATION tasks (max TPR_shift - sFAR)
        chosen = {}
        for m in a.methods:
            best = None
            for w in a.windows:
                sc = load_method(a.scores, pol, m, recs, w)
                if not sc:
                    continue
                res, _, _, _ = evaluate_config(recs, sc, a.alpha, val_tasks)
                obj = np.nan_to_num(res["TPR_shift"]) - np.nan_to_num(res["sFAR"])
                if best is None or obj > best[0]:
                    best = (obj, w)
            if best:
                chosen[m] = best[1]

        # -- main table on TEST tasks with bootstrap CIs (Table III)
        md.append(f"\n**Main results** (alpha={a.alpha}, test tasks {sorted(test_tasks)}, window chosen on val tasks)\n")
        md.append("| method | w | sFAR ↓ | TPR (shifted fail) ↑ | AUROC ↑ | clean FAR | lead (steps) |\n|---|---|---|---|---|---|---|")
        per_method = {}
        for m, w in chosen.items():
            sc = load_method(a.scores, pol, m, recs, w)
            res, boots, E, lam = evaluate_config(recs, sc, a.alpha, test_tasks, a.bootstrap, rng)
            per_method[m] = (res, boots, E, lam, sc)
            md.append(f"| {m} | {w} | {fmt(res['sFAR'], *ci(boots, 'sFAR'))} | {fmt(res['TPR_shift'], *ci(boots, 'TPR_shift'))} | "
                      f"{fmt(res['AUROC_shift'], *ci(boots, 'AUROC_shift'), pct=False)} | {fmt(res['clean_FAR'])} | "
                      f"{fmt(res['lead_median'], pct=False)} |")
            summary[f"{pol}/{m}"] = dict(res, window=w, sFAR_ci=ci(boots, "sFAR"), TPR_ci=ci(boots, "TPR_shift"),
                                         AUROC_ci=ci(boots, "AUROC_shift"), per_family={}, lofo={})
            # ablation "no windowing": same method at w = 1 on the same test episodes
            res1, _, _, _ = evaluate_config(recs, load_method(a.scores, pol, m, recs, 1), a.alpha, test_tasks)
            summary[f"{pol}/{m}"]["w1"] = {k: res1[k] for k in ("sFAR", "TPR_shift", "AUROC_shift", "clean_FAR")}

        # -- paired difference vs reference (same bootstrap resamples on identical episodes)
        if a.reference in per_method:
            md.append(f"\n**Paired difference vs `{a.reference}`** (Δ = method − reference; 95% CI)\n")
            md.append("| method | ΔsFAR | ΔTPR |\n|---|---|---|")
            ref = per_method[a.reference]
            for m, (res, boots, E, lam, sc) in per_method.items():
                if m == a.reference:
                    continue
                dS, dT = _paired(ref, (res, boots, E, lam, sc), recs, a, rng, test_tasks)
                md.append(f"| {m} | {fmt(*dS)} | {fmt(*dT)} |")
                summary[f"{pol}/{m}"]["paired"] = dict(ref=a.reference, dsFAR=list(dS), dTPR=list(dT))

        # -- per family (sFAR / TPR)
        fams = sorted({r["family"] for r in recs.values() if r["kind"] == "plus"})
        md.append("\n**Per family** (sFAR / TPR_shift, %)\n")
        md.append("| method | " + " | ".join(fams) + " |\n|---|" + "---|" * len(fams))
        for m, (res, boots, E, lam, sc) in per_method.items():
            cells = []
            for f in fams:
                Ef = subset(E, (E["family"] == f) | (~E["shifted"]))
                r_ = compute_metrics(Ef, lam)
                cells.append(f"{fmt(r_['sFAR'])} / {fmt(r_['TPR_shift'])}")
                summary[f"{pol}/{m}"]["per_family"][f] = [r_["sFAR"], r_["TPR_shift"]]
            md.append(f"| {m} | " + " | ".join(cells) + " |")

        # -- leave-one-family-out: choose window WITHOUT family f (val tasks), report on f (test tasks)
        md.append("\n**Leave-one-family-out** (sFAR / TPR_shift on the held-out family, %)\n")
        md.append("| method | " + " | ".join(fams) + " |\n|---|" + "---|" * len(fams))
        for m in chosen:
            cells = []
            for f in fams:
                best = None
                others = [x for x in fams if x != f]
                for w in a.windows:
                    sc = load_method(a.scores, pol, m, recs, w)
                    res, _, _, _ = evaluate_config(recs, sc, a.alpha, val_tasks, families=others)
                    obj = np.nan_to_num(res["TPR_shift"]) - np.nan_to_num(res["sFAR"])
                    if best is None or obj > best[0]:
                        best = (obj, w)
                sc = load_method(a.scores, pol, m, recs, best[1])
                res, _, _, _ = evaluate_config(recs, sc, a.alpha, test_tasks, families=[f])
                cells.append(f"{fmt(res['sFAR'])} / {fmt(res['TPR_shift'])}")
                summary[f"{pol}/{m}"]["lofo"][f] = [res["sFAR"], res["TPR_shift"]]
            md.append(f"| {m} | " + " | ".join(cells) + " |")

    # -- same shift, different harm: alarm rate vs failure rate per (policy, family)
    if len(a.policies) > 1:
        md.append("\n## Same shift, different harm\n")
        md.append("Pearson r between alarm rate and failure rate across (policy, family) cells "
                  "(a policy-aware alarm should be close to 1).\n")
        md.append("| method | r | cells |\n|---|---|---|")
        points = defaultdict(list)
        for pol in a.policies:
            recs = load_results(a.rollouts, pol)
            for m in a.methods:
                key = f"{pol}/{m}"
                if key not in summary:
                    continue
                sc = load_method(a.scores, pol, m, recs, summary[key]["window"])
                lam = summary[key]["lambda"]
                for f in sorted({r["family"] for r in recs.values() if r["kind"] == "plus"}):
                    ids = [i for i, r in recs.items() if r["family"] == f and r["split"] == "test" and i in sc
                           and r["task_idx"] in test_tasks]
                    if not ids:
                        continue
                    fail = 1 - np.mean([recs[i]["success"] for i in ids])
                    alarm = np.mean([sc[i]["S"] > lam for i in ids])
                    points[m].append((pol, f, fail, alarm))
        rows = []
        for m, pts in points.items():
            x = np.array([q[2] for q in pts]); y = np.array([q[3] for q in pts])
            r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else float("nan")
            md.append(f"| {m} | {r:.2f} | {len(pts)} |")
            summary.setdefault("_sameshift_r", {})[m] = r
            rows += [dict(method=m, policy=q[0], family=q[1], failure_rate=q[2], alarm_rate=q[3]) for q in pts]
        with open(os.path.join(a.out, "same_shift_points.json"), "w") as f:
            json.dump(rows, f, indent=1)

    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("\n".join(md))
    print(f"\nwrote {a.out}/report.md")


def _paired(ref, cur, recs, a, rng, test_tasks):
    """Bootstrap the difference on identical resampled episodes."""
    (_, _, Er, lr, scr), (_, _, Ec, lc, scc) = ref, cur
    ids = [i for i in recs if i in scr and i in scc and recs[i]["split"] == "test" and recs[i]["task_idx"] in test_tasks]
    calib = [i for i in recs if i in scr and i in scc and recs[i]["split"] == "calib" and recs[i]["success"]]
    Sr = np.array([scr[i]["S"] for i in ids]); Sc = np.array([scc[i]["S"] for i in ids])
    Cr = np.array([scr[i]["S"] for i in calib]); Cc = np.array([scc[i]["S"] for i in calib])
    succ = np.array([recs[i]["success"] for i in ids], bool)
    shift = np.array([recs[i]["kind"] == "plus" for i in ids], bool)
    dS, dT = [], []
    for _ in range(max(a.bootstrap, 1)):
        ci_ = rng.integers(0, len(calib), len(calib)); ti = rng.integers(0, len(ids), len(ids))
        lr_ = conformal_threshold(Cr[ci_], a.alpha); lc_ = conformal_threshold(Cc[ci_], a.alpha)
        ss = shift[ti] & succ[ti]; sf = shift[ti] & ~succ[ti]
        fr, fc = Sr[ti] > lr_, Sc[ti] > lc_
        if ss.any():
            dS.append(fc[ss].mean() - fr[ss].mean())
        if sf.any():
            dT.append(fc[sf].mean() - fr[sf].mean())
    lam_r = conformal_threshold(Cr, a.alpha); lam_c = conformal_threshold(Cc, a.alpha)
    ss, sf = shift & succ, shift & ~succ
    pS = (Sc > lam_c)[ss].mean() - (Sr > lam_r)[ss].mean() if ss.any() else float("nan")
    pT = (Sc > lam_c)[sf].mean() - (Sr > lam_r)[sf].mean() if sf.any() else float("nan")
    q = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v else (float("nan"),) * 2
    return (pS, *q(dS)), (pT, *q(dT))


if __name__ == "__main__":
    main()
