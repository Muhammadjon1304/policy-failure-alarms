// A1 portrait poster from one layout: poster/poster.html (printed to PDF by Chrome) and an
// editable poster/Failure_Alarms_Poster.pptx with the same positions. Units: inches.
const pptxgen = require("pptxgenjs"), fs = require("fs"), path = require("path");
const { applyTheme } = require(process.env.APPLY_THEME);
const { ROOT, S, pct, get, FAMS, success, THEME } = require("./common.js");
const W = 23.39, HH = 33.11, H = THEME.colors, E = [];
const GITHUB = process.env.GITHUB_URL || "github.com/Muhammadjon1304/policy-failure-alarms";
const rect = (x, y, w, h, c, r = 0) => E.push({ k: "rect", x, y, w, h, c, r });
// runs: string, or array of paragraphs; a paragraph is a string or [[text, {b, c}], ...]
const text = (t, x, y, w, h, o = {}) => E.push({ k: "text", t: Array.isArray(t) ? t : [t], x, y, w, h, s: 27, c: "dk1", ...o });
const image = (f, x, y, w, h, alt) => E.push({ k: "img", f, x, y, w, h, alt });
const b = (t, c) => [t, { b: true, c }];
const h2 = (t, x, y, w = 10.4) => text(t, x, y, w, 0.75, { s: 42, b: true, c: "dk2" });
// Simple bar chart. series: [{name, c, v: []}]
function bars(x, y, w, h, labels, series, o = {}) {
  const base = y + h - 1.15, top = y + 0.55, g = w / labels.length, bw = (g * 0.82) / series.length, fs_ = o.s || 22;
  labels.forEach((l, i) => {
    series.forEach((q, j) => {
      const hh = Math.max(0.03, ((base - top) * q.v[i]) / 100), bx = x + i * g + g * 0.09 + j * bw;
      rect(bx, base - hh, bw * 0.92, hh, q.c);
      text(o.d ? q.v[i].toFixed(1) : String(Math.round(q.v[i])), bx - 0.2, base - hh - 0.46, bw * 0.92 + 0.4, 0.42, { s: fs_, b: true, a: "center" });
    });
    text(l, x + i * g, base + 0.1, g, 0.4, { s: 22, a: "center" });
  });
  rect(x, base, w, 0.025, "accent4");
  let lx = x + 0.1;
  series.forEach((q) => { rect(lx, y + h - 0.43, 0.32, 0.32, q.c); text(q.name, lx + 0.45, y + h - 0.49, 4.5, 0.42, { s: 22 }); lx += 0.45 + q.name.length * 0.155 + 0.5; });
}
const L = 0.95, R = 12.05, CW = 10.4;

rect(0, 0, W, 7.35, "dk2");
image("slides/brand/cau_logo_white.png", W - 0.95 - 4.6, 0.95, 4.6, 4.6 * 142 / 1101, "Central Asian University");
text("Telling Harmless from Harmful Visual Change", L, 0.85, 16.7, 1.0, { s: 50, b: true, c: "lt1" });
text("Policy-aware failure alarms for robot policies", L, 2.0, 21.5, 0.8, { s: 40, c: "accent6" });
text("Muhammadjon Parpiyev 230274 · Shohjahon Razzoqov 230385 · Mardonali Fayzullayev 230423", L, 3.0, 21.5, 0.5, { s: 25, c: "lt1" });
text(`Project P20, CS3-23 · Computer Vision 4-COV-10-413 · Central Asian University · Code: ${GITHUB}`, L, 3.5, 21.5, 0.5, { s: 22, c: "accent4" });
const [k0, k1] = get("dino_knn", "sFAR"), [o0, o1] = get("cf_drift", "sFAR");
text(`Asking the policy cut false alarms from ${k0}% to ${o0}% for a robot with a wrist camera. Without that camera, it did not help.`, L, 4.75, 21.5, 2.0, { s: 50, b: true, c: "lt1" });

let y = 7.95;
h2("Question", L, y);
text(["A robot policy turns camera images into arm movements. Some visual changes make it fail; others are harmless. Alarms that look for unfamiliar images confuse the two.",
  [b("Can we raise fewer false alarms on changed scenes where the robot still succeeds, without detecting fewer failures?")]], L, y + 0.85, CW, 3.2, { s: 25 });
h2("Gap in earlier work", R, y);
text(["FAIL-Detect (2025): on unfamiliar episodes that still succeed, its true-negative rate falls to near zero.", "FIPER (2025): tested only on geometric changes.",
  [b("Our test: "), ["label each episode by what the policy really did, then count alarms on the successes.", {}]]], R, y + 0.85, CW, 3.2, { s: 25 });

y = 12.1;
rect(0, y, W, 6.95, "lt2");
h2("Method: remove the change and ask the policy again", L, y + 0.4, 21);
const cw = 4.9, gap = 0.63;
[["1. Find", "Mark the patches that differ from the demonstrations, using DINOv2 features (red)."],
 ["2. Replace", "Fill them with pixels from the nearest demonstration image (green, sketch only)."],
 ["3. Ask twice", "Run the policy on both images with the same random noise. Compare the actions."],
 ["4. Alarm", "Fire when the action drift passes a threshold set on clean, successful episodes."]].forEach(([a, d], i) => {
  const x = L + i * (cw + gap);
  if (i === 0) image("slides/img/light_patches.png", x + 0.85, y + 1.4, 3.2, 3.2, "Dark scene with changed patches in red");
  if (i === 1) image("slides/img/light_replaced_schematic.png", x + 0.85, y + 1.4, 3.2, 3.2, "Sketch: changed patches filled from a demonstration");
  if (i === 2) [["Real image", "A", "accent1"], ["Edited image", "B", "accent5"]].forEach(([t, n, c], j) => { rect(x, y + 1.4 + j * 1.7, cw, 1.5, c, 0.15); text([t, `policy → action ${n}`], x, y + 1.65 + j * 1.7, cw, 1.1, { s: 27, b: true, c: "lt1", a: "center", sp: 0 }); });
  if (i === 3) image("slides/img/alarm_curve.png", x, y + 1.4, cw, cw * 2 / 3, "Alarm score crossing its threshold");
  text(a, x, y + 4.75, cw, 0.55, { s: 32, b: true });
  text(d, x, y + 5.35, cw, 1.4, { s: 23 });
});

y = 19.6;
h2("Experiment", L, y);
text([[b("Simulator: "), ["LIBERO-Spatial, with camera, light, background, layout and sensor-noise changes from LIBERO-Plus.", {}]],
  [b("Two policies: "), ["Diffusion Policy with and without a wrist camera. Same data and architecture.", {}]],
  [b("Episodes: "), ["598 per policy. Tasks 0–1 for tuning, tasks 2–9 for testing.", {}]],
  [b("Baselines: "), ["DINOv2 k-NN and Mahalanobis distance (image unfamiliarity). Same episodes and calibration.", {}]]], L, y + 0.85, CW, 4.2, { s: 25 });
h2("Same change, different harm", R, y);
text("Robot success rate, % (80 clean, 46–48 changed episodes per bar)", R, y + 0.75, CW, 0.45, { s: 22 });
bars(R, y + 1.15, CW, 3.75, FAMS.map((f) => f[0]), [{ name: "With wrist camera", c: "dk2", v: success[0] }, { name: "Without wrist camera", c: "accent3", v: success[1] }], { s: 20 });

y = 25.0 - 0.1;
h2("Results", L, y);
const M = [["Action drift (ours)", "cf_drift", "accent1"], ["DINOv2 k-NN", "dino_knn", "accent2"], ["Whole-image swap", "whole_image", "accent4"]];
const ser = (k) => M.map(([name, m, c]) => ({ name, c, v: get(m, k) })), two = ["With wrist camera", "Without wrist camera"];
text([[b("False alarms, %"), [" on 99 successful changed episodes (lower is better)", {}]]], L, y + 0.8, CW, 0.45, { s: 22 });
bars(L, y + 1.15, CW, 3.6, two, ser("sFAR"), { s: 26, d: 1 });
text([[b("Detected failures, %"), [" of 139 failed changed episodes (higher is better)", {}]]], R, y + 0.8, CW, 0.45, { s: 22 });
bars(R, y + 1.15, CW, 3.6, two, ser("TPR_shift"), { s: 26, d: 1 });
const iv = (p, k) => { const [m, lo, hi] = S[`${p}/cf_drift`].paired[k].map((v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(pct(v)).toFixed(1)); return `${m} points [${lo}, ${hi}]`; };
text([[b("Ours minus k-NN [95% interval]. "), [`With wrist camera: false alarms ${iv("dp_wrist", "dsFAR")}, detected failures ${iv("dp_wrist", "dTPR")}. Without: ${iv("dp_nowrist", "dsFAR")} and ${iv("dp_nowrist", "dTPR")}.`, {}]]], L, y + 4.85, 21.5, 0.85, { s: 21 });

y = 30.75 - 0.05;
rect(0, y - 0.1, W, HH - y + 0.1, "dk2");
[["Where it fails", "One darker scene caused a missed failure with the wrist camera and a false alarm without it. Replacing the whole image gave fewer false alarms (but fewer detected failures), so finding the patches is not shown to matter."],
 ["Conclusion and limits", "Supported for one policy of two. One task suite, one training seed, simulation only. FIPER, FAIL-Detect and STAC were not run. Next: run them and train more seeds."]].forEach(([a, d], i) => {
  const x = i ? R : L;
  text(a, x, y + 0.08, CW, 0.5, { s: 28, b: true, c: "lt1" });
  text(d, x, y + 0.6, CW, 1.25, { s: 21, c: "lt1" });
});
text("Built on LIBERO, LIBERO-Plus, Diffusion Policy and DINOv2. Run on free Kaggle GPUs. AI assistance: Claude (Anthropic) helped with code, evaluation, text and poster.", L, HH - 0.5, 21.5, 0.35, { s: 15, c: "accent4" });

const paras = (e) => e.t.map((p) => (typeof p === "string" ? [[p, {}]] : p));
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const html = `<!doctype html><html lang="en"><meta charset="utf-8"><title>Telling Harmless from Harmful Visual Change</title><style>@page{size:594mm 841mm;margin:0}*{box-sizing:border-box}body{margin:0;position:relative;width:${W}in;height:${HH - 0.02}in;overflow:hidden;font-family:Arial,Helvetica,sans-serif;-webkit-print-color-adjust:exact}div,img{position:absolute}p{margin:0;line-height:1.2}</style>` +
  E.map((e) => {
    const box = `left:${e.x}in;top:${e.y}in;width:${e.w}in;height:${e.h}in;`;
    if (e.k === "rect") return `<div style="${box}background:#${H[e.c]};border-radius:${e.r}in"></div>`;
    if (e.k === "img") return `<img alt="${e.alt}" src="../${e.f}" style="${box}">`;
    return `<div class="t" style="${box}font-size:${e.s}pt;color:#${H[e.c]};text-align:${e.a || "left"};font-weight:${e.b ? 700 : 400}">` + paras(e).map((p, i) => `<p style="margin-top:${i ? (e.sp ?? e.s * 0.45) : 0}pt">` + p.map(([t, o]) => (o.b ? `<b>${esc(t)}</b>` : esc(t))).join("") + "</p>").join("") + "</div>";
  }).join("\n") + "</html>";
fs.mkdirSync(path.join(ROOT, "poster"), { recursive: true });
fs.writeFileSync(path.join(ROOT, "poster/poster.html"), html);

(async () => {
  const p = new pptxgen(), map = { dk1: "text1", lt1: "background1", dk2: "text2", lt2: "background2" }, col = (c) => p.SchemeColor[map[c] || c];
  p.defineLayout({ name: "A1", width: W, height: HH }); p.layout = "A1"; p.title = "Telling Harmless from Harmful Visual Change";
  p.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };
  const s = p.addSlide();
  E.forEach((e) => {
    const pos = { x: e.x, y: e.y, w: e.w, h: e.h };
    if (e.k === "rect") s.addShape(e.r ? p.shapes.ROUNDED_RECTANGLE : p.shapes.RECTANGLE, { ...pos, fill: { color: col(e.c) }, ...(e.r ? { rectRadius: e.r } : {}) });
    else if (e.k === "img") s.addImage({ ...pos, path: path.join(ROOT, e.f), altText: e.alt });
    else {
      const ps = paras(e), runs = [];
      ps.forEach((q, i) => q.forEach(([t, o], j) => runs.push({ text: t, options: { bold: !!(e.b || o.b), ...(j === q.length - 1 && i < ps.length - 1 ? { breakLine: true } : {}), paraSpaceAfter: i < ps.length - 1 ? (e.sp ?? e.s * 0.45) : 0 } })));
      s.addText(runs, { ...pos, isTextBox: true, margin: 0, fontSize: e.s, color: col(e.c), align: e.a || "left", valign: "top" });
    }
  });
  const f = path.join(ROOT, "poster/Failure_Alarms_Poster.pptx");
  await p.writeFile({ fileName: f }); await applyTheme(f, THEME); console.log("wrote poster");
})();
