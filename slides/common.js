// Shared theme, results and spoken script for build_slides.js and build_poster.js.
// Every result number is read from runs/eval/summary.json.
const fs = require("fs"), path = require("path");
const ROOT = path.join(__dirname, "..");
const S = JSON.parse(fs.readFileSync(path.join(ROOT, "runs/eval/summary.json")));
const pct = (x) => Math.round(x * 1000) / 10;
const POL = ["dp_wrist", "dp_nowrist"];
const METHODS = [["Action drift (ours)", "cf_drift"], ["DINOv2 k-NN", "dino_knn"], ["DINOv2 Mahalanobis", "dino_maha"], ["Whole-image swap", "whole_image"]];
const get = (m, k) => POL.map((p) => pct(S[`${p}/${m}`][k]));
const FAMS = [["Clean", "clean"], ["Camera", "camera"], ["Light", "light"], ["Background", "background"], ["Layout", "layout"], ["Noise", "noise"]];
const success = POL.map((p) => FAMS.map(([, f]) => pct(S._success[p][f][1])));
const THEME = { name: "Failure Alarms", headFontFace: "Arial", bodyFontFace: "Arial", colors: {
  dk1: "1B2631", lt1: "FFFFFF", dk2: "22313F", lt2: "EEF2F5", accent1: "C0392B", accent2: "2471A3",
  accent3: "7FA6C4", accent4: "AAB7C0", accent5: "1E7B3A", accent6: "B9770E", hlink: "2471A3", folHlink: "5B6C79" } };
const img = (n) => path.join(ROOT, "slides/img", n + ".png");
module.exports = { ROOT, S, pct, POL, METHODS, get, FAMS, success, THEME, img };
