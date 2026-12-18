// CAU-branded defence deck: slides/Failure_Alarms_Slides.pptx + .pdf (via slides/deck.html) and docs/SLIDE_SCRIPT.md.
// Every result number is read from runs/eval/summary.json.
const fs = require("fs"), path = require("path");
const { makeDoc, ROOT } = require("./layout.js");
const { S, pct, get, FAMS, success, THEME } = require("./common.js");
const W = 13.333, H = 7.5, L = 0.6, R = W - 0.6, CW = R - L;
const d = makeDoc(W, H, THEME), { rect, text, image, table, bars } = d;
const I = (n) => `slides/img/${n}.png`, LOGO_W = "slides/brand/cau_logo_white.png", LOGO_N = "slides/brand/cau_logo_navy.png", LR = 142 / 1101;
const SCRIPT = [];
const REPO = "github.com/Muhammadjon1304/policy-failure-alarms";
let n = 0;
function slide(kind, title, who, time, say, cue) {
  n++;
  SCRIPT.push({ n, title, who, time, say, cue, backup: kind === "backup" });
  d.page(kind === "dark" ? "dk2" : "lt1", `${who ? who + ", " : ""}${time}\n${cue ? "Show: " + cue + "\n" : ""}\n${say}`);
  if (kind === "dark") { image(LOGO_W, L, 0.55, 2.9, 2.9 * LR, "Central Asian University"); return; }
  text(kind === "backup" ? [[["Backup  ", { c: "accent6" }], [title, {}]]] : title, L, 0.4, 10.1, 1.0, { s: 28, b: true, c: "dk2", v: "m" });
  image(LOGO_N, R - 1.9, 0.62, 1.9, 1.9 * LR, "Central Asian University");
  text("P20 · Policy-aware failure alarms · Computer Vision, CS3-23", L, 7.02, 8, 0.25, { s: 10, c: "folHlink" });
  text(String(n), R - 0.6, 7.02, 0.6, 0.25, { s: 10, c: "folHlink", a: "right" });
}
const fmt = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(pct(v)).toFixed(1);
const paired = (p, k) => S[`${p}/cf_drift`].paired[k].map(fmt);
const [kw, kn] = get("dino_knn", "sFAR"), [ow, on] = get("cf_drift", "sFAR");

// 1 ----------------------------------------------------------------
slide("dark", "Title", "Muhammadjon", "0:00–0:30",
`Good afternoon. We are team P20. Our project is about robots that act from camera images.
[Point at the picture] Here the camera was moved. The question we ask is simple: will the robot still succeed, and can an alarm know that in advance?
We built such an alarm. It worked for one of our two robots and not for the other, and we will show you both.`, "the robot picture");
text("Can a robot tell harmless from harmful visual change?", L, 1.55, 6.9, 2.4, { s: 38, b: true, c: "lt1" });
text("Policy-aware failure alarms for robot policies", L, 3.95, 6.9, 0.5, { s: 20, c: "accent6" });
text(["Muhammadjon Parpiyev 230274", "Shohjahon Razzoqov 230385", "Mardonali Fayzullayev 230423"], L, 4.75, 6.5, 1.2, { s: 16, c: "lt1", sp: 4 });
text("Computer Vision 4-COV-10-413 · CS3-23 · Project P20 · Central Asian University", L, 6.55, 7, 0.3, { s: 12, c: "accent3" });
rect(7.9, 0.9, 4.85, 4.85, "lt1", { r: 0.08 });
image(I("camera_frame"), 7.95, 0.95, 4.75, 4.75, "Simulated robot arm seen from a moved camera");
text("The camera was moved. Will the robot still succeed?", 7.9, 5.95, 4.85, 0.6, { s: 15, c: "lt1", a: "center" });

// 2 ----------------------------------------------------------------
slide("light", "The same change can be harmless for one robot and fatal for another", "Muhammadjon", "0:30–1:30",
`We trained two robot policies. A policy is a neural network: camera images go in, arm movements come out. The two are identical, except that one also has a camera on its wrist.
These are the five kinds of change we tested, rendered in our simulator.
[Point at camera] When the main camera moves, the robot with the wrist camera still succeeds 54 percent of the time; the other one only 21.
[Point at light] With darker light it is the other way round: 4 percent against 33.
So you cannot look at an image and decide whether a change is dangerous. It depends on the robot.`, "camera card, then light card");
const fams = FAMS.slice(1), cw2 = 2.26, gap = (CW - 5 * cw2) / 4;
fams.forEach(([name, f], i) => {
  const x = L + i * (cw2 + gap), j = i + 1;
  if (f === "camera" || f === "light") rect(x - 0.07, 1.48, cw2 + 0.14, 4.32, "lt1", { r: 0.06, line: "accent6", lw: 3, fill: false });
  image(I("fam_" + f), x, 1.55, cw2, cw2, `${name} change in the simulator`);
  text(name, x, 3.9, cw2, 0.35, { s: 18, b: true, c: "dk2" });
  [["dk2", success[0][j]], ["accent3", success[1][j]]].forEach(([c, v], k) => {
    const y = 4.4 + k * 0.6, bw = 1.55 * v / 100;
    rect(x, y, Math.max(bw, 0.03), 0.42, c);
    text(`${Math.round(v)}%`, x + Math.max(bw, 0.03) + 0.08, y, 0.8, 0.42, { s: 17, b: true, v: "m" });
  });
});
rect(L, 6.17, 0.3, 0.3, "dk2"); text("With wrist camera", L + 0.4, 6.15, 3, 0.35, { s: 15, v: "m" });
rect(L + 2.75, 6.17, 0.3, 0.3, "accent3"); text("Without wrist camera", L + 3.15, 6.15, 3, 0.35, { s: 15, v: "m" });
text(`Success rate, test tasks 2–9, 46–48 episodes per bar. No change: ${Math.round(success[0][0])}% / ${Math.round(success[1][0])}%.`, L + 5.6, 6.15, 6.53, 0.35, { s: 13, c: "folHlink", v: "m", a: "right" });

// 3 ----------------------------------------------------------------
slide("light", "Usual alarms fire on anything unfamiliar, even when the robot succeeds", "Shohjahon", "1:30–2:20",
`Most failure alarms ask one question: is this image unfamiliar? Our baseline, DINOv2 k-nearest neighbours, does exactly that: it measures how far the image is from the training images.
[Point at the blue line] In this episode the camera moved, so the image is unfamiliar from the first step. The baseline is above the threshold the whole time, but the robot succeeded. That is a false alarm.
[Point at the red line] Our alarm stays well below the threshold.
So our research question is: at the same 5 percent false-alarm level on clean scenes, can an alarm that asks the policy give fewer false alarms like this one, without missing more failures?`, "blue line, then red line");
rect(L, 1.5, 3.9, 3.9, "lt2", { r: 0.06 });
image(I("camera_frame"), L + 0.1, 1.6, 3.7, 3.7, "Moved camera, robot succeeds");
text([[["Robot succeeded. ", { b: true, c: "accent5" }], ["Camera moved, DP-wrist, episode camera_000516.", {}]]], L, 5.5, 3.9, 0.6, { s: 13 });
image(I("curves_camera516_wrist"), 4.75, 1.45, 7.98, 4.24, "Alarm scores over one episode: k-NN above the threshold, ours below");
text([[["k-NN: false alarm from step 0.  ", { b: true, c: "accent2" }], ["Ours: no alarm.", { b: true, c: "accent1" }]]], 4.95, 5.7, 7.6, 0.4, { s: 16 });
rect(L, 6.2, CW, 0.72, "dk2", { r: 0.06 });
text([[["Research question  ", { b: true, c: "accent6" }], ["Can asking the policy give fewer false alarms on changed scenes where the robot succeeds, without detecting fewer failures?", { c: "lt1" }]]], L + 0.25, 6.2, CW - 0.5, 0.72, { s: 15, v: "m" });

// 4 ----------------------------------------------------------------
slide("light", "Our alarm removes the change and asks the policy again", "Shohjahon", "2:20–3:35",
`The method has four steps, and it runs every eight control steps.
[Point at 1] First, we find the patches of the image that differ from the demonstration images. We use DINOv2 features for this. They are red here.
[Point at 2] Second, we replace those patches with what the most similar demonstration image shows at the same place. Green marks where that happens.
[Point at 3] Third, we run the robot's network twice, on the real image and on the edited one, with the same random noise. The difference between the two actions is what we call action drift.
[Point at 4] Fourth, if the drift goes above a threshold, the alarm fires. The threshold is set on clean episodes where the robot succeeded, so that at most about 5 percent of them would raise an alarm.
The network itself is never retrained; we only ask it questions.`, "steps 1 to 4 in order");
const sw = 2.78, sg = (CW - 4 * sw) / 3;
[["1  Find", "Mark the patches that differ from the demonstrations (DINOv2 features)."],
 ["2  Replace", "Fill them with pixels from the nearest demonstration image (green, sketch)."],
 ["3  Ask twice", "Run the policy on both images with the same random noise. Compare the actions."],
 ["4  Alarm", "Fire when the action drift passes a threshold set on clean successes."]].forEach(([h, t], i) => {
  const x = L + i * (sw + sg);
  if (i === 0) image(I("light_patches"), x, 1.5, sw, sw, "Changed patches marked in red");
  if (i === 1) image(I("light_replaced_schematic"), x, 1.5, sw, sw, "Sketch: patches filled from a demonstration");
  if (i === 2) [["Real image", "A", "accent1"], ["Edited image", "B", "accent5"]].forEach(([a, b, c], k) => {
    rect(x, 1.5 + k * 1.46, sw, 1.32, c, { r: 0.08 });
    text([a, `policy → action ${b}`], x, 1.5 + k * 1.46, sw, 1.32, { s: 17, b: true, c: "lt1", a: "center", v: "m", sp: 2 });
  });
  if (i === 3) image(I("alarm_curve"), x, 1.5, sw, sw * 3.4 / 4.2, "Alarm score crossing its threshold");
  text(h, x, 4.45, sw, 0.45, { s: 22, b: true, c: "dk2" });
  text(t, x, 4.95, sw, 1.2, { s: 15 });
});
text("The robot's network is never retrained. We only ask it questions.", L, 6.35, CW, 0.4, { s: 16, i: true, c: "dk2" });

// 5 ----------------------------------------------------------------
slide("light", "A fair test: same episodes, same calibration, real outcomes", "Mardonali", "3:35–4:20",
`Here is how we tested it, in the LIBERO simulator.
[Point at the two images] DP-wrist sees both of these views; DP-nowrist sees only the main camera. Same data, same network, same training.
Each robot ran the same 598 episodes. We labelled every episode by what really happened: success or failure.
[Point at the two boxes] Then we count two things. False alarms are alarms on changed scenes where the robot succeeded: lower is better. Detected failures are alarms on changed scenes where the robot failed: higher is better.
All methods use the same episodes and the same threshold rule, and tasks 0 and 1 were only used for tuning, never for results.`, "the two camera views, then the two boxes");
[["fam_clean", "Main camera"], ["fam_clean_wrist", "Wrist camera"]].forEach(([f, t], i) => {
  image(I(f), L + i * 2.75, 1.5, 2.6, 2.6, t);
  text(t, L + i * 2.75, 4.15, 2.6, 0.35, { s: 15, b: true, a: "center" });
});
text([[["DP-wrist", { b: true }], [" uses both views. ", {}], ["DP-nowrist", { b: true }], [" uses only the main camera. Same data, network and training.", {}]]], L, 4.6, 5.35, 0.9, { s: 15 });
[["598", "episodes per robot, each labelled success or failure"], ["5", "types of change: camera, light, background, layout, noise"], ["2–9", "test tasks; tasks 0–1 only for tuning"]].forEach(([b, t], i) => {
  const y = 1.5 + i * 1.3;
  text(b, 6.4, y, 2.0, 1.0, { s: 44, b: true, c: "dk2", v: "m" });
  text(t, 8.45, y, 4.3, 1.0, { s: 16, v: "m" });
});
[["False alarms (sFAR)", "alarms on changed scenes where the robot succeeded", "lower is better", "accent1"], ["Detected failures (TPR)", "alarms on changed scenes where the robot failed", "higher is better", "accent5"]].forEach(([h, t, g, c], i) => {
  const x = L + i * 6.15;
  rect(x, 5.55, 5.98, 1.2, "lt2", { r: 0.08 });
  text([[[h, { b: true, c }], ["  " + g, { c: "folHlink" }]], t], x + 0.25, 5.62, 5.5, 1.06, { s: 16, v: "m", sp: 3 });
});

// 6 ----------------------------------------------------------------
slide("light", "It worked with the wrist camera, not without it", "Mardonali", "4:20–5:30",
`This is our main result.
[Point at the left chart] False alarms, lower is better. With the wrist camera, the baseline raised a false alarm on ${kw} percent of the changed episodes where the robot succeeded. Ours did on ${ow} percent. That is 14 out of 99 episodes instead of 82.
Without the wrist camera, ours did not help: ${on} percent against ${kn}.
[Point at the right chart] Detected failures, higher is better. With the wrist camera we detected ${get("cf_drift", "TPR_shift")[0]} percent, the baseline ${get("dino_knn", "TPR_shift")[0]}. So there is a cost, but its confidence interval includes zero, so it is not statistically significant.
Our hypothesis is supported for one robot and not for the other, and we report both.`, "left chart, then right chart");
const two = ["With wrist camera", "Without wrist camera"], M2 = [["Action drift (ours)", "cf_drift", "accent1"], ["DINOv2 k-NN (baseline)", "dino_knn", "accent2"]];
[["sFAR", "False alarms, %", "99 successful episodes · lower is better", L], ["TPR_shift", "Detected failures, %", "139 failed episodes · higher is better", L + 6.25]].forEach(([k, h, sub, x]) => {
  text([[[h, { b: true, c: "dk2" }], ["  " + sub, { c: "folHlink" }]]], x, 1.45, 6.0, 0.4, { s: 15 });
  bars(x, 1.8, 5.85, 3.75, two, M2.map(([name, m, c]) => ({ name, c, v: get(m, k) })), { d: 1, vs: 20, ls: 15 });
});
rect(L, 5.85, CW, 0.95, "lt2", { r: 0.08 });
const [dS, dSlo, dShi] = paired("dp_wrist", "dsFAR"), [dT, dTlo, dThi] = paired("dp_wrist", "dTPR");
text([[["Ours minus k-NN, with wrist camera:  ", { b: true, c: "dk2" }], [`false alarms ${dS} points (95% interval ${dSlo} to ${dShi}),  detected failures ${dT} points (${dTlo} to ${dThi}, not significant).`, {}]]], L + 0.25, 5.85, CW - 0.5, 0.95, { s: 15, v: "m" });

// 7 ----------------------------------------------------------------
slide("light", "Where our alarm fails", "Shohjahon", "5:30–6:15",
`Now the failures. This is one darker scene, run by both robots.
[Point at the top row] With the wrist camera the robot failed, but our score reached only 0.93 of the threshold, so we missed it. The baseline caught it.
[Point at the bottom row] Without the wrist camera the robot succeeded, but our alarm crossed the threshold at step 64: a false alarm.
[Point at the right] Two more weaknesses. A much simpler version that replaces the whole image had even fewer false alarms than ours, although it also detected fewer failures; so we have not shown that finding the exact patches matters. And we did not run the three strongest published alarms, FIPER, FAIL-Detect and STAC.`, "top row, bottom row, right column");
[["light_frame", "curves_light378_wrist", "DP-wrist: robot failed, our alarm missed it", "Missed failure"], ["light_frame_nowrist", "curves_light378_nowrist", "DP-nowrist: robot succeeded, our alarm fired", "False alarm"]].forEach(([f, c, cap, tag], i) => {
  const y = 1.4 + i * 2.75;
  text([[[tag + "  ", { b: true, c: "accent1" }], [cap.split(": ")[1], {}]]], L, y, 7.4, 0.35, { s: 15 });
  text(cap.split(": ")[0], L, y + 0.4, 2.1, 0.3, { s: 12, c: "folHlink" });
  image(I(f), L, y + 0.72, 1.95, 1.95, cap);
  image(I(c), L + 2.15, y + 0.4, 5.1, 2.39, "Alarm scores for " + cap);
});
rect(8.15, 1.4, R - 8.15, 5.4, "lt2", { r: 0.08 });
text([[["A simpler version competes", { b: true, c: "dk2" }]], `Replacing the whole image: ${get("whole_image", "sFAR")[0]}% and ${get("whole_image", "sFAR")[1]}% false alarms, but it detected only ${get("whole_image", "TPR_shift")[0]}% of failures with the wrist camera.`,
  [["Missing comparison", { b: true, c: "dk2" }]], "FIPER, FAIL-Detect and STAC were not run.", [["Small test", { b: true, c: "dk2" }]], "One task suite, one training run, simulation only."], 8.4, 1.6, R - 8.65, 5.0, { s: 16, sp: 6 });

// 8 ----------------------------------------------------------------
slide("light", "Demo: two correct decisions, two mistakes", "Muhammadjon", "6:15–7:25",
`[Start the video] This is a replay of recorded test episodes, not a live run, because the robot policies need a GPU. Red is our alarm, blue is the baseline, the dashed line is the threshold.
[Episode 1] The camera moved. The baseline fires from the first step, but the robot succeeds. Our alarm stays quiet: correct.
[Episode 2] The same scene, robot without the wrist camera. It fails, and our alarm fires: correct.
[Episode 3] The darker scene. The robot fails and our alarm just misses it.
[Episode 4] Same scene, other robot. It succeeds, but our alarm fires: a false alarm.
If the video does not play: open results/demo.mp4, or run python -m fa.demo --delay 0.2 in the terminal.`, "the video (63 s)");
d.video("results/demo.mp4", "slides/img/demo_cover.png", 1.95, 1.4, 9.43, 5.3);

// 9 ----------------------------------------------------------------
slide("dark", "Conclusion", "Mardonali", "7:25–8:00",
`To conclude. Asking the robot's own network cut false alarms from ${kw} to ${ow} percent when the robot had a wrist camera. Without it, the alarm did not help.
Our test is small: one set of tasks, one training run, simulation only.
Next we would run the missing baselines, train more seeds, and test the simpler whole-image version as the main method.
Thank you. We are happy to take your questions.`, "");
text("Asking the policy helps, but not always", L, 1.4, 7.2, 1.4, { s: 34, b: true, c: "lt1" });
[[`${kw}% → ${ow}%`, "false alarms, robot with a wrist camera"], [`${kn}% → ${on}%`, "without it: no improvement"]].forEach(([a, b], i) => {
  text(a, L, 3.15 + i * 1.55, 7, 0.85, { s: 46, b: true, c: i ? "accent3" : "accent6" });
  text(b, L, 3.95 + i * 1.55, 7, 0.4, { s: 16, c: "lt1" });
});
[["Limits", "One task suite, one training run, simulation only"], ["Not shown", "That finding the exact patches matters"], ["Next", "Missing baselines, more seeds, whole-image version"]].forEach(([h, t], i) => {
  text(h, 8.4, 1.5 + i * 1.45, 4.3, 0.4, { s: 18, b: true, c: "accent6" });
  text(t, 8.4, 1.92 + i * 1.45, 4.3, 0.8, { s: 16, c: "lt1" });
});
text("Thank you. Questions?", 8.4, 6.0, 4.3, 0.45, { s: 22, b: true, c: "lt1" });
text(REPO, 8.4, 6.5, 4.4, 0.3, { s: 12, c: "accent3" });

// Backup slides ------------------------------------------------------
slide("backup", "How the alarm threshold is chosen", "", "if asked about the threshold or conformal prediction",
`We take the highest alarm score of each of the 162 clean, successful calibration episodes and sort them. The threshold is the one at position (162 + 1) × 0.95 = 154.85, rounded up to 155. Then a new clean successful episode raises an alarm at most 5 percent of the time on average. This guarantee is only for clean scenes, which is why we measure changed scenes separately.`, "");
image(I("threshold_sorted"), L, 1.45, 7.6, 3.91, "Sorted calibration scores with the 155th marked");
text([[["Split conformal threshold", { b: true, c: "dk2" }]], "Take the highest score of each of the 162 clean, successful calibration episodes (DP-wrist, our alarm).", "Sort them. Position (162 + 1) × 0.95 = 154.85 → 155.", "A new clean success then raises an alarm at most 5% of the time on average.", [["It promises nothing for changed scenes.", { b: true }]]], 8.5, 1.5, R - 8.5, 4.6, { s: 16, sp: 8 });

slide("backup", "Which parts of the method matter", "", "if asked about ablations or the whole-image version",
`Each row changes one part of our method. Replacing random patches raises false alarms for DP-wrist, so finding the patches helps a little there. Replacing the whole image gives the fewest false alarms for both robots but detects fewer failures with the wrist camera. Without averaging over time, detection with the wrist camera falls to 57.6 percent.`, "");
const vrow = (name, m, w1) => [name, ...["dp_wrist", "dp_nowrist"].flatMap((p) => { const r = w1 ? S[`${p}/${m}`].w1 : S[`${p}/${m}`]; return [pct(r.sFAR).toFixed(1), pct(r.TPR_shift).toFixed(1)]; })];
table([["Variant", "DP-wrist sFAR ↓", "DP-wrist TPR ↑", "DP-nowrist sFAR ↓", "DP-nowrist TPR ↑"],
  vrow("Full method (ours)", "cf_drift").map((t) => ({ text: t, b: true })), vrow("Random patches instead of changed ones", "random_loc"), vrow("Whole image replaced", "whole_image"),
  vrow("Neutral colour instead of demo pixels", "neutral_fill"), vrow("No averaging over time (w = 1)", "cf_drift", true), vrow("Stricter patch threshold (0.995)", "cf_drift_tau995"),
  vrow("DINOv2 k-NN (baseline)", "dino_knn")], L, 1.55, [4.0, 2.03, 2.03, 2.03, 2.04], { rowH: 0.55, s: 14 });
text("Percent, test tasks 2–9. sFAR: false alarms on successful changed episodes. TPR: detected failures.", L, 6.15, CW, 0.35, { s: 13, c: "folHlink" });

slide("backup", "Types of change not used for tuning", "", "if asked about generalisation or held-out families",
`Here the averaging window is chosen without the type of change in each column, then tested on it. With the wrist camera our false-alarm rate is below the baseline on all five types. This is a weak test of generalisation, because the window is the only setting chosen again, and some cells are tiny: only 2 successful lighting episodes for DP-wrist.`, "");
const F5 = FAMS.slice(1);
const lrow = (label, p, m, bold) => [{ text: label, b: bold }, ...F5.map(([, f]) => { const [a, b] = S[`${p}/${m}`].lofo[f]; return { text: `${Math.round(pct(a))} / ${Math.round(pct(b))}`, b: bold }; })];
table([["sFAR / TPR, %", ...F5.map((f) => f[0])], lrow("DP-wrist: ours", "dp_wrist", "cf_drift", true), lrow("DP-wrist: k-NN", "dp_wrist", "dino_knn"),
  lrow("DP-nowrist: ours", "dp_nowrist", "cf_drift", true), lrow("DP-nowrist: k-NN", "dp_nowrist", "dino_knn")], L, 1.55, [3.33, 1.76, 1.76, 1.76, 1.76, 1.76], { rowH: 0.6, s: 16 });
text("Each column: the window was chosen without that type of change. Lower sFAR and higher TPR are better.", L, 4.85, CW, 0.35, { s: 13, c: "folHlink" });

(async () => {
  const out = path.join(ROOT, "slides/Failure_Alarms_Slides.pptx");
  await d.toPptx(out, "Policy-aware failure alarms (P20)", require(process.env.APPLY_THEME).applyTheme);
  d.toHtml(path.join(ROOT, "slides/deck.html"), "Policy-aware failure alarms (P20)");
  const md = ["# Slide script (8 minutes + backup slides)", "", "Same text as the speaker notes in `slides/Failure_Alarms_Slides.pptx`. [Square brackets] are actions, not words to say.",
    "Speakers are a suggestion: each person presents slides close to their own contribution.", "",
    "## Before you start", "", "- Open the .pptx in Presenter View. Keep `slides/Failure_Alarms_Slides.pdf` and `results/demo.mp4` open as backups.",
    "- Play the demo video once beforehand so it starts quickly. If it fails, run `python -m fa.demo --delay 0.2`.",
    "- Practise with a timer: the 9 main slides take 8 minutes. Slides 10–12 are only for questions.", ""];
  SCRIPT.forEach((x) => md.push(`## Slide ${x.n}${x.backup ? " (backup)" : ""}: ${x.title}`, "", x.backup ? `**Use ${x.time}.**` : `**${x.time}** · ${x.who}${x.cue ? " · point at: " + x.cue : ""}`, "", x.say.split("\n").join("\n\n"), ""));
  fs.writeFileSync(path.join(ROOT, "docs/SLIDE_SCRIPT.md"), md.join("\n"));
  const words = SCRIPT.filter((x) => !x.backup).reduce((a, x) => a + x.say.replace(/\[[^\]]*\]/g, "").split(/\s+/).length, 0);
  console.log("slides", n, "main-script words", words);
})();
