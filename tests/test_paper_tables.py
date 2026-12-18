"""fa.evaluate -> fa.paper_tables on synthetic two-policy data (CPU only)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fake_run(tmp, rng):
    for pol, p_cam in (("dp_wrist", 0.2), ("dp_nowrist", 0.7)):
        rd = os.path.join(tmp, "rollouts", pol)
        os.makedirs(rd)
        recs, i = [], 0
        for split, n in (("calib", 160), ("test", 120)):
            for _ in range(n):
                recs.append(dict(ep_id=f"c{i}", kind="clean", family="clean", split=split,
                                 task_idx=int(rng.integers(0, 10)), success=bool(rng.random() < 0.95), n_steps=200))
                i += 1
        for fam, p_fail in (("camera", p_cam), ("light", 0.1), ("noise", 0.3)):
            for _ in range(120):
                recs.append(dict(ep_id=f"s{i}", kind="plus", family=fam, split="test",
                                 task_idx=int(rng.integers(0, 10)), success=bool(rng.random() > p_fail), n_steps=200))
                i += 1
        with open(os.path.join(rd, "results_shard0.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        for m in ("cf_drift", "dino_knn", "random_loc", "cf_drift_tau995"):
            od = os.path.join(tmp, "scores", pol, m)
            os.makedirs(od)
            for r in recs:
                d = rng.normal(0, 1, 25)
                if m.startswith("cf_drift") and not r["success"]:
                    d[10:] += 3
                if m == "dino_knn" and r["kind"] == "plus":
                    d += 3
                np.savez(os.path.join(od, r["ep_id"] + ".npz"), d=d, t=np.arange(25) * 8)


def test_tables_from_eval():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        _fake_run(tmp, rng)
        ev, out = os.path.join(tmp, "eval"), os.path.join(tmp, "results")
        subprocess.run([sys.executable, "-m", "fa.evaluate", "--rollouts", os.path.join(tmp, "rollouts"),
                        "--scores", os.path.join(tmp, "scores"), "--policies", "dp_wrist", "dp_nowrist",
                        "--methods", "cf_drift", "dino_knn", "random_loc", "cf_drift_tau995", "--windows", "1", "3",
                        "--bootstrap", "100", "--out", ev], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-m", "fa.paper_tables", "--eval", ev, "--out", out],
                       check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        s = json.load(open(os.path.join(ev, "summary.json")))
        main = open(os.path.join(out, "main_rows.tex")).read()
        # the CF-drift sFAR printed in the table is exactly the one in summary.json
        assert f"{100 * s['dp_wrist/cf_drift']['sFAR']:.1f}" in main
        assert "DP-nowrist" in main and "CF drift" in main
        # validation tasks are excluded from the success table
        assert sum(v[0] for v in s["_success"]["dp_wrist"].values()) < 120 + 3 * 120
        abl = open(os.path.join(out, "ablation_rows.tex")).read()
        assert "No windowing" in abl and "Random-location" in abl and "0.995" in abl
        assert "camera" in s["dp_wrist/cf_drift"]["lofo"]
        assert os.path.exists(os.path.join(out, "sameshift.pdf"))
        assert "\\newcommand{\\sFARWristCfDrift}" in open(os.path.join(out, "numbers.tex")).read()
        # paired differences and same-shift correlations are saved and exported as macros
        nums = open(os.path.join(out, "numbers.tex")).read()
        v, lo, hi = s["dp_wrist/cf_drift"]["paired"]["dsFAR"]
        assert lo <= v <= hi
        assert f"\\newcommand{{\\DsFARWristCfDrift}}{{{100 * v:.1f} [" in nums
        assert "\\newcommand{\\SameShiftRCfDrift}" in nums and "cf_drift" in s["_sameshift_r"]
