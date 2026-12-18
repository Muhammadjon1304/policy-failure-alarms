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
// Central Asian University colours, read from centralasian.uz: navy 05164E / 0B1230, blue 1F3375, gold CC9C32.
const THEME = { name: "CAU", headFontFace: "Arial", bodyFontFace: "Arial", colors: {
  dk1: "0B1230", lt1: "FFFFFF", dk2: "05164E", lt2: "EEF1F7", accent1: "C0392B", accent2: "3A64B0",
  accent3: "9FB3D9", accent4: "B4BCCB", accent5: "1E7B3A", accent6: "CC9C32", hlink: "1F3375", folHlink: "5B6478" } };
const img = (n) => path.join(ROOT, "slides/img", n + ".png");
module.exports = { ROOT, S, pct, POL, METHODS, get, FAMS, success, THEME, img };
