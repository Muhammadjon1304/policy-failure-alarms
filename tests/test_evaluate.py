"""Checks the evaluation maths on synthetic data (runs on CPU, no simulator needed).

  python -m pytest tests -q        (or: python tests/test_evaluate.py)
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fa.evaluate import auroc, conformal_threshold, windowed  # noqa: E402


def test_windowed():
    d = np.array([0, 2, 4, 6.0])
    assert np.allclose(windowed(d, 1), d)
    assert np.allclose(windowed(d, 2), [0, 1, 3, 5])
    assert np.allclose(windowed(d, 3), [0, 1, 2, 4])


def test_conformal_coverage():
    rng = np.random.default_rng(0)
    alpha, n, fars = 0.05, 200, []
    for _ in range(400):
        cal = rng.normal(size=n)
        lam = conformal_threshold(cal, alpha)
        fars.append((rng.normal(size=5000) > lam).mean())
    assert np.mean(fars) <= alpha + 0.005, np.mean(fars)   # guarantee holds on average
    assert conformal_threshold(np.arange(10.0), 0.05) == float("inf")  # too few calib points -> never fire


def test_auroc():
    assert auroc(np.array([2, 3.0]), np.array([0, 1.0])) == 1.0
    assert auroc(np.array([1.0]), np.array([1.0])) == 0.5
    rng = np.random.default_rng(1)
    a = auroc(rng.normal(1, 1, 4000), rng.normal(0, 1, 4000))
    assert abs(a - 0.76) < 0.02  # Phi(1/sqrt 2)


def test_end_to_end():
    """A drift-like detector (fires on failures) must beat an OOD-like one (fires on any shift) on sFAR."""
    import subprocess

    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as tmp:
        rd = os.path.join(tmp, "rollouts", "pol"); os.makedirs(rd)
        recs = []
        i = 0
        for split, n in (("calib", 200), ("test", 200)):
            for _ in range(n):
                recs.append(dict(ep_id=f"c{i}", kind="clean", family="clean", split=split,
                                 task_idx=int(rng.integers(0, 10)), success=bool(rng.random() < 0.97), n_steps=200)); i += 1
        for fam, p_fail in (("light", 0.1), ("camera", 0.6)):
            for _ in range(300):
                recs.append(dict(ep_id=f"s{i}", kind="plus", family=fam, split="test",
                                 task_idx=int(rng.integers(0, 10)), success=bool(rng.random() > p_fail), n_steps=200)); i += 1
        with open(os.path.join(rd, "results_shard0.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        for m in ("drift", "ood"):
            od = os.path.join(tmp, "scores", "pol", m); os.makedirs(od)
            for r in recs:
                base = rng.normal(0, 1, 25)
                if m == "drift" and not r["success"]:
                    base[10:] += 3
                if m == "ood" and r["kind"] == "plus":
                    base += 3
                np.savez(os.path.join(od, r["ep_id"] + ".npz"), d=base, t=np.arange(25) * 8)
        out = os.path.join(tmp, "eval")
        cmd = [sys.executable, "-m", "fa.evaluate", "--rollouts", os.path.join(tmp, "rollouts"),
               "--scores", os.path.join(tmp, "scores"), "--policies", "pol", "--methods", "drift", "ood",
               "--windows", "1", "3", "--bootstrap", "200", "--reference", "ood", "--out", out]
        subprocess.run(cmd, check=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       stdout=subprocess.DEVNULL)
        s = json.load(open(os.path.join(out, "summary.json")))
        assert s["pol/drift"]["sFAR"] < 0.2 < s["pol/ood"]["sFAR"], s
        assert s["pol/drift"]["TPR_shift"] > 0.8
        assert s["pol/drift"]["clean_FAR"] < 0.12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(name, "ok")
