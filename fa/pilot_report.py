"""Pilot gate report (proposal milestone 'Reproduce', 7 Dec 2026).

Per policy: success per family, whether BOTH harmful (fail) and harmless (success) shifted
episodes occur, seconds per episode, measured log size per episode. With a full manifest it
projects rollout GPU-hours against the free Kaggle quota and the log storage against Kaggle's
output limit.

Gate (all must hold):
  1. every policy has clean success >= --min_clean (DP should be clearly competent on clean tasks)
  2. under shift, every policy has both successes and failures (else no harm labels to learn from)
  3. the policies differ on camera shift by >= --min_gap success points ("same shift, different harm")

  python -m fa.pilot_report --policies dp_wrist dp_nowrist --full_manifest $FA_RUNS/manifest.jsonl
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from fa.paths import runs_dir


def load(rollouts, policy):
    recs = {}
    for fp in glob.glob(os.path.join(rollouts, policy, "results_shard*.jsonl")):
        for line in open(fp):
            r = json.loads(line)
            old = recs.get(r["ep_id"])
            # later lines (re-runs) win, but an error never hides a finished run (file order is arbitrary)
            if old is None or r.get("error") is None or old.get("error") is not None:
                recs[r["ep_id"]] = r
    return recs


def npz_size(rollouts, policy, r):
    if r.get("npz_bytes"):
        return r["npz_bytes"]
    fp = os.path.join(rollouts, policy, "episodes", f"{r['ep_id']}.npz")
    return os.path.getsize(fp) if os.path.exists(fp) else None


def report_policy(rollouts, policy):
    recs = load(rollouts, policy)
    ok = [r for r in recs.values() if r.get("error") is None]
    err = [r for r in recs.values() if r.get("error") is not None]
    by = defaultdict(list)
    for r in ok:
        by[r["family"] if r["kind"] == "plus" else "clean"].append(r)
    print(f"\n=== {policy}: {len(ok)} episodes ok, {len(err)} errors")
    print(f"{'family':12s} {'n':>4s} {'success%':>9s} {'#succ':>6s} {'#fail':>6s}  sec/ep  MB/ep")
    rates = {}
    for f, rs in sorted(by.items()):
        s = np.array([bool(r["success"]) for r in rs])
        sec = np.mean([r["seconds"] for r in rs])
        sizes = [x for x in (npz_size(rollouts, policy, r) for r in rs) if x]
        mb = np.mean(sizes) / 1e6 if sizes else float("nan")
        flag = "" if f == "clean" or (s.any() and (~s).any()) else "   <-- only one outcome"
        print(f"{f:12s} {len(rs):4d} {100 * s.mean():9.1f} {s.sum():6d} {(~s).sum():6d}  {sec:6.1f} {mb:6.2f}{flag}")
        rates[f] = (100 * s.mean(), s)
    for r in err[:5]:
        print("error:", r["ep_id"], str(r["error"])[:200])
    sec = np.mean([r["seconds"] for r in ok]) if ok else float("nan")
    sizes = [x for x in (npz_size(rollouts, policy, r) for r in ok) if x]
    return dict(rates=rates, sec=sec, mb=np.mean(sizes) / 1e6 if sizes else float("nan"), n_ok=len(ok))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rollouts", default=None)
    p.add_argument("--policies", nargs="+", default=["dp_wrist", "dp_nowrist"])
    p.add_argument("--policy", default=None, help="(old flag) single policy")
    p.add_argument("--full_manifest", default=None)
    p.add_argument("--gpu_hours_per_week", type=float, default=30.0, help="Kaggle quota per account (verify!)")
    p.add_argument("--accounts", type=int, default=4)
    p.add_argument("--output_gb", type=float, default=20.0, help="Kaggle /kaggle/working limit (verify!)")
    p.add_argument("--parallel", type=int, default=1, help="rollout processes per GPU in the full run")
    p.add_argument("--min_clean", type=float, default=70.0)
    p.add_argument("--min_gap", type=float, default=15.0)
    a = p.parse_args()
    rollouts = a.rollouts or runs_dir("rollouts")
    policies = [a.policy] if a.policy else a.policies

    res = {pol: report_policy(rollouts, pol) for pol in policies}
    res = {k: v for k, v in res.items() if v["n_ok"]}
    if not res:
        print("no finished episodes found")
        return

    if a.full_manifest:
        n = sum(1 for _ in open(a.full_manifest))
        print(f"\n=== projection for full manifest ({n} episodes per policy)")
        tot_h, tot_gb = 0.0, 0.0
        for pol, r in res.items():
            h = n * r["sec"] / 3600 / a.parallel
            gb = n * r["mb"] / 1e3
            tot_h, tot_gb = tot_h + h, tot_gb + gb
            print(f"{pol:12s} {r['sec']:.1f} s/ep -> {h:.1f} GPU-h rollouts;  {r['mb']:.2f} MB/ep -> {gb:.1f} GB logs")
        weekly = a.gpu_hours_per_week * a.accounts
        print(f"total rollouts: {tot_h:.1f} GPU-h = {tot_h / weekly:.2f} weeks of {a.accounts} accounts x "
              f"{a.gpu_hours_per_week:.0f} h  (scoring adds ~+30-50%)")
        print(f"total logs: {tot_gb:.1f} GB vs {a.output_gb:.0f} GB Kaggle output per session"
              + ("  <-- TOO BIG: shard across sessions/datasets or lower --log_size" if tot_gb > 0.8 * a.output_gb
                 else "  (fits)"))

    print("\n=== pilot gate")
    passed = True
    for pol, r in res.items():
        clean = r["rates"].get("clean", (float("nan"), None))[0]
        ok1 = clean >= a.min_clean
        shifted = np.concatenate([s for f, (_, s) in r["rates"].items() if f != "clean"] or [np.array([], bool)])
        ok2 = shifted.size > 0 and shifted.any() and (~shifted).any()
        print(f"[{'PASS' if ok1 else 'FAIL'}] {pol}: clean success {clean:.1f}% (need >= {a.min_clean:.0f}%)")
        print(f"[{'PASS' if ok2 else 'FAIL'}] {pol}: shifted episodes have both outcomes "
              f"({int(shifted.sum())} succ / {int((~shifted).sum())} fail)")
        passed &= ok1 and ok2
    if len(res) >= 2:
        cams = {pol: r["rates"]["camera"][0] for pol, r in res.items() if "camera" in r["rates"]}
        if len(cams) >= 2:
            gap = max(cams.values()) - min(cams.values())
            ok3 = gap >= a.min_gap
            print(f"[{'PASS' if ok3 else 'FAIL'}] camera-shift success differs by {gap:.1f} points "
                  f"(need >= {a.min_gap:.0f}): " + ", ".join(f"{k} {v:.1f}%" for k, v in cams.items()))
            passed &= ok3
        else:
            print("[FAIL] camera family missing for some policy")
            passed = False
    print("GATE PASSED" if passed else "GATE NOT PASSED (see FAIL lines; small pilots are noisy -- check n)")


if __name__ == "__main__":
    main()
