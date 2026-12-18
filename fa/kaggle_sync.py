"""Carry results across Kaggle sessions / accounts.

Kaggle sessions end after <= 12 h and only /kaggle/working is kept (as the notebook's output).
Two ways to continue later:

  1. Attach the previous notebook's output (or a dataset) as an INPUT of the next notebook,
     then `restore` copies what you need into $FA_DATA / $FA_RUNS (inputs are read-only):
        python -m fa.kaggle_sync restore --include "data/dp_*.hdf5" "data/dp_runs/**"
     Files already present are skipped, so resuming never overwrites newer work.

  2. `publish` a folder as a private Kaggle Dataset version (needs a Kaggle API token; on Kaggle
     add it under Add-ons -> Secrets as KAGGLE_API_TOKEN). Teammates attach the dataset to their
     notebook (share it with them first), and you download it to the Mac:
        python -m fa.kaggle_sync publish --src /kaggle/working --slug fa-runs-dp-wrist \
            --title "FA runs dp_wrist" --include "runs/**"
        kaggle datasets download <user>/fa-runs-dp-wrist -p runs_dl --unzip        # on the Mac
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import tarfile
import zipfile

from fa.paths import data_dir, runs_dir

INPUT_ROOT = "/kaggle/input"


def find_roots(input_root=INPUT_ROOT, max_depth=4):
    """Folders under /kaggle/input that contain a data/ or runs/ folder (or data.zip/runs.tar ...)."""
    roots = []
    for cur, dirs, files in os.walk(input_root):
        depth = cur[len(input_root):].count(os.sep)
        names = set(dirs) | {os.path.splitext(f)[0] for f in files if f.endswith((".zip", ".tar"))}
        if {"data", "runs"} & names:
            roots.append(cur)
            dirs[:] = []
        elif depth >= max_depth:
            dirs[:] = []
    return sorted(roots)


def _match(rel, include):
    return not include or any(fnmatch.fnmatch(rel, pat) for pat in include)


def restore(input_root=INPUT_ROOT, include=None, dest_data=None, dest_runs=None, dry=False):
    """Copy data/** and runs/** from every input root into FA_DATA / FA_RUNS. Returns #files copied."""
    dest = {"data": dest_data or data_dir(), "runs": dest_runs or runs_dir()}
    n = 0
    for root in find_roots(input_root):
        for top in ("data", "runs"):
            base = root
            for ext, opener in ((".zip", zipfile.ZipFile), (".tar", tarfile.open)):
                arch = os.path.join(root, top + ext)
                if os.path.isfile(arch) and not os.path.isdir(os.path.join(root, top)):
                    print(f"extracting {arch}")
                    base = os.path.join("/tmp/fa_restore", os.path.basename(root))
                    with opener(arch) as z:
                        names = z.namelist() if hasattr(z, "namelist") else z.getnames()
                        # archives hold either the folder itself ("data/...") or only its contents
                        has_top = all(n.split("/")[0] == top for n in names if n.strip("/"))
                        if not dry:
                            z.extractall(base if has_top else os.path.join(base, top))
            src_top = os.path.join(base, top)
            if not os.path.isdir(src_top):
                continue
            for cur, _, files in os.walk(src_top):
                for f in files:
                    src = os.path.join(cur, f)
                    rel = os.path.relpath(src, base)                 # e.g. data/dp_runs/x/latest.ckpt
                    if not _match(rel, include):
                        continue
                    dst = os.path.join(dest[top], os.path.relpath(src, src_top))
                    if os.path.exists(dst):
                        continue
                    n += 1
                    if dry:
                        print("would copy", rel)
                        continue
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
    print(f"restored {n} files into {dest['data']} / {dest['runs']}")
    return n


def kaggle_user():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "username" in line:
            return line.split(":", 1)[1].strip()
    raise RuntimeError("cannot determine Kaggle username; set KAGGLE_USERNAME")


def load_kaggle_secret():
    """On Kaggle, read the API token from the notebook's Secrets add-on (never hard-code it)."""
    if os.environ.get("KAGGLE_API_TOKEN") or os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")):
        return
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
    except Exception as exc:  # not on Kaggle, or secret not attached
        print("no KAGGLE_API_TOKEN secret:", exc)


def publish(src, slug, title, include=None, message="update", stage="/tmp/fa_publish"):
    """Stage matching files (hard links where possible, so no extra disk) and create/version the dataset."""
    load_kaggle_secret()
    user = kaggle_user()
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    n = 0
    for cur, _, files in os.walk(src):
        for f in files:
            s = os.path.join(cur, f)
            rel = os.path.relpath(s, src)
            if not _match(rel, include) or rel.startswith("dataset-metadata"):
                continue
            d = os.path.join(stage, rel)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)
            n += 1
    meta = {"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    with open(os.path.join(stage, "dataset-metadata.json"), "w") as fh:
        json.dump(meta, fh)
    exists = subprocess.run(["kaggle", "datasets", "status", f"{user}/{slug}"],
                            capture_output=True, text=True).returncode == 0
    cmd = (["kaggle", "datasets", "version", "-p", stage, "-m", message, "--dir-mode", "zip"] if exists else
           ["kaggle", "datasets", "create", "-p", stage, "--dir-mode", "zip"])  # new datasets are private
    print(f"{'versioning' if exists else 'creating'} {user}/{slug} with {n} files")
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("restore")
    r.add_argument("--input_root", default=INPUT_ROOT)
    r.add_argument("--include", nargs="*", default=None, help="glob(s) on paths like data/... or runs/...")
    r.add_argument("--dry", action="store_true")
    q = sub.add_parser("publish")
    q.add_argument("--src", default="/kaggle/working")
    q.add_argument("--slug", required=True)
    q.add_argument("--title", required=True)
    q.add_argument("--include", nargs="*", default=None)
    q.add_argument("--message", default="update")
    a = p.parse_args()
    if a.cmd == "restore":
        restore(a.input_root, a.include, dry=a.dry)
    else:
        publish(a.src, a.slug, a.title, a.include, a.message)


if __name__ == "__main__":
    main()
