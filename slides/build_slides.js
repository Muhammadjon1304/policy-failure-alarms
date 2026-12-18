const pptxgen = require("pptxgenjs"), path = require("path");
const { applyTheme } = require(process.env.APPLY_THEME);
const { ROOT, METHODS, get, FAMS, success, THEME, img } = require("./common.js");
const script = require("./script.js");
const out = path.join(ROOT, "slides/Failure_Alarms_Slides.pptx");
const p = new pptxgen(), C = p.SchemeColor, H = THEME.colors;
p.layout = "LAYOUT_WIDE"; p.title = "Policy-Aware Failure Alarms"; p.author = "P20, CS3-23";
p.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const ttl = (color, o) => ({ placeholder: { options: { name: "title", type: "title", bold: true, align: "left", margin: 0, color, ...o }, text: "" } });
const num = { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: C.accent4, align: "right" };
p.defineSlideMaster({ title: "Dark", background: { color: C.text2 }, objects: [ttl(C.background1, { x: 0.7, y: 0.9, w: 7.2, h: 2.4, fontSize: 40, valign: "top" })] });
p.defineSlideMaster({ title: "Content", background: { color: C.background1 }, slideNumber: num, objects: [ttl(C.text1, { x: 0.7, y: 0.45, w: 11.9, h: 0.9, fontSize: 34, valign: "middle" })] });
let n = 0;
const add = (master, title) => { const s = p.addSlide({ masterName: master }); s.addText(title, { placeholder: "title" }); s.addNotes(`${script[n].who}, ${script[n].time}\n\n${script[n].say}`); n++; return s; };
const T = (s, t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 18, color: C.text1, valign: "top", ...o });
const pic = (s, name, x, y, w, alt) => s.addImage({ path: img(name), x, y, w, h: w, altText: alt });
const chart = (s, data, title, x, y, w, h, o = {}) => s.addChart(p.charts.BAR, data, { x, y, w, h, barDir: "col", barGrouping: "clustered", showTitle: !!title, title, titleFontSize: 16, titleColor: C.text1, titleFontFace: "+mn-lt", titleBold: true,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: C.text1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0", valAxisMinVal: 0, valAxisMaxVal: 110, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
  catAxisLabelFontSize: 14, catAxisLabelColor: C.text1, catAxisLabelFontFace: "+mn-lt", showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: C.text1, legendFontFace: "+mn-lt", barGapWidthPct: 45, ...o });

let s = add("Dark", "Can a robot tell harmless from harmful visual change?");
T(s, "Policy-aware failure alarms for robot policies", 0.7, 3.45, 7, 0.5, { fontSize: 22, color: C.accent3 });
T(s, "Ravshan Jumanazarov 230835\nMuhammadjon Parpiyev 230274\nShohjahon Razzoqov 230385\nMardonali Fayzullayev 230423", 0.7, 4.5, 7, 1.4, { fontSize: 16, color: C.background1 });
T(s, "P20, CS3-23, Computer Vision, Central Asian University", 0.7, 6.4, 7, 0.35, { fontSize: 13, color: C.accent4 });
pic(s, "camera_frame", 8.3, 1.2, 4.3, "Simulated robot arm seen from a moved camera");
T(s, "The camera moved. Will the robot still succeed?", 8.3, 5.65, 4.3, 0.4, { fontSize: 14, color: C.background1 });

const L = FAMS.map((f) => f[0]);
s = add("Content", script[1].title);
chart(s, [{ name: "With wrist camera", labels: L, values: success[0] }, { name: "Without wrist camera", labels: L, values: success[1] }], "Robot success rate (%)", 0.6, 1.5, 8.2, 5.3, { chartColors: [C.text2, C.accent3] });
T(s, "Move the camera", 9.2, 2.0, 3.5, 0.35, { bold: true, fontSize: 20 });
T(s, "The robot without a wrist camera suffers more.", 9.2, 2.45, 3.4, 0.9);
T(s, "Change the light", 9.2, 3.7, 3.5, 0.35, { bold: true, fontSize: 20 });
T(s, "The robot with a wrist camera suffers more.", 9.2, 4.15, 3.4, 0.9);
T(s, "Test tasks 2–9; 80 clean and 46–48 changed episodes per bar", 9.2, 5.9, 3.4, 0.6, { fontSize: 12, color: C.text2 });

s = add("Content", script[2].title);
[[0.7, C.accent2, "Usual alarm", "Is this image unfamiliar?", "Fires on almost any visible change, even when the robot is doing fine."],
 [6.85, C.accent1, "Our alarm", "Would the robot act differently without this change?", "Should fire only when the change affects the robot's decision."]].forEach(([x, col, a, q, d]) => {
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y: 1.65, w: 5.8, h: 3.2, rectRadius: 0.12, fill: { color: C.background2 }, objectName: a });
  T(s, a, x + 0.4, 1.95, 5, 0.35, { color: col, bold: true });
  T(s, q, x + 0.4, 2.4, 5, 1.2, { fontSize: 26, bold: true });
  T(s, d, x + 0.4, 3.85, 5, 0.8);
});
T(s, [{ text: "Research question: ", options: { bold: true } }, { text: "does our alarm give fewer false alarms on changed episodes that still succeed, without detecting fewer failures?" }], 0.7, 5.35, 11.9, 0.9, { fontSize: 20 });

s = add("Content", script[3].title);
[["light_patches", "1. Find", "Mark the patches that differ from the demonstrations (red)."], ["light_replaced_schematic", "2. Replace", "Fill them from the nearest demonstration image (green, sketch)."], [null, "3. Ask twice", "Run the policy on both images with the same noise. Compare the actions."], ["alarm_curve", "4. Alarm", "Fire when the action drift passes the calibrated threshold."]].forEach(([im, h, d], i) => {
  const x = 0.7 + i * 3.07, w = 2.7;
  if (im === "alarm_curve") s.addImage({ path: img(im), x, y: 2.05, w, h: 1.8, altText: "Alarm score rising above its threshold" });
  else if (im) pic(s, im, x, 1.6, w, h);
  else [["Real image", 1.6], ["Edited image", 3.15]].forEach(([t, y], k) => {
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.15, rectRadius: 0.1, fill: { color: k ? C.accent5 : C.accent1 }, objectName: t });
    s.addText(`${t}\n→ policy → action ${k ? "B" : "A"}`, { x, y, w, h: 1.15, isTextBox: true, align: "center", valign: "middle", fontSize: 15, bold: true, color: C.background1 });
  });
  T(s, h, x, 4.55, w, 0.4, { fontSize: 22, bold: true });
  T(s, d, x, 5.05, w, 1.3, { fontSize: 16 });
});

s = add("Content", script[4].title);
[["2", "robots, identical except for the wrist camera"], ["5", "types of change: camera, light, background, layout, sensor noise"], ["598", "episodes per robot, labelled by what really happened"]].forEach(([b, t], i) => {
  const x = 0.7 + i * 4.1;
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y: 1.65, w: 3.7, h: 2.5, rectRadius: 0.12, fill: { color: C.background2 }, objectName: "Fact " + b });
  T(s, b, x + 0.3, 1.85, 3.1, 1.0, { fontSize: 60, bold: true, color: C.text2 });
  T(s, t, x + 0.3, 3.0, 3.1, 1.0, { fontSize: 16 });
});
const hd = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
s.addTable([[hd("What really happened"), hd("Alarm fires"), hd("We call it"), hd("We want it")], ["Changed scene, robot succeeds", "Wrongly", "False alarm (sFAR)", "Low"], ["Changed scene, robot fails", "Correctly", "Detected failure (TPR)", "High"]],
  { x: 0.7, y: 4.65, w: 11.9, colW: [4.4, 2.2, 3.5, 1.8], rowH: 0.5, fontSize: 16, color: C.text1, valign: "middle", border: { type: "solid", pt: 0.75, color: C.accent4 } });

s = add("Content", script[5].title);
const cols = [C.accent1, C.accent2], two = ["With wrist camera", "Without wrist camera"], M2 = METHODS.slice(0, 2);
[["sFAR", "False alarms, % (lower is better)", 0.6], ["TPR_shift", "Detected failures, % (higher is better)", 6.8]].forEach(([k, t, x]) =>
  chart(s, M2.map(([name, m]) => ({ name, labels: two, values: get(m, k) })), t, x, 1.5, 5.9, 4.2, { chartColors: cols, dataLabelFontSize: 16 }));
T(s, "With the wrist camera, the false-alarm drop is clear: −69 points, 95% interval −79 to −20. The loss of detected failures is −14 points, interval −38 to +2, so it is uncertain.", 0.7, 5.95, 11.9, 0.8, { fontSize: 16 });

s = add("Content", script[6].title);
pic(s, "light_frame", 0.7, 1.6, 3.7, "Dark scene in the simulator");
T(s, "One darker scene, two mistakes", 0.7, 5.4, 3.7, 0.4, { fontSize: 14 });
[["Missed failure", "With the wrist camera the robot failed. Our score reached 0.93 of the threshold."], ["False alarm", "Without the wrist camera the robot succeeded, but our alarm fired."], ["A simpler version competes", `Replacing the whole image: ${get("whole_image", "sFAR")[0]}% and ${get("whole_image", "sFAR")[1]}% false alarms, but fewer detected failures.`], ["Missing comparison", "FIPER, FAIL-Detect and STAC were not run."]].forEach(([h, d], i) => {
  const y = 1.6 + i * 1.22;
  T(s, h, 5.0, y, 7.6, 0.38, { fontSize: 20, bold: true, color: i < 2 ? C.accent1 : C.text1 });
  T(s, d, 5.0, y + 0.42, 7.6, 0.65, { fontSize: 16 });
});

s = add("Content", "Demo: two correct decisions, two mistakes");
s.addMedia({ type: "video", path: path.join(ROOT, "results/demo.mp4"), cover: "image/png;base64," + require("fs").readFileSync(process.env.DEMO_COVER).toString("base64"), x: 1.9, y: 1.5, w: 9.5, h: 5.34 });

s = add("Dark", script[8].title);
s.addText([{ text: `${get("dino_knn", "sFAR")[0]}% → ${get("cf_drift", "sFAR")[0]}%`, options: { fontSize: 54, bold: true, color: C.background1, breakLine: true } }, { text: "false alarms with a wrist camera", options: { fontSize: 18, color: C.accent3 } }], { x: 0.7, y: 3.3, w: 6.8, h: 1.5, isTextBox: true, margin: 0, valign: "top" });
s.addText([{ text: `${get("dino_knn", "sFAR")[1]}% → ${get("cf_drift", "sFAR")[1]}%`, options: { fontSize: 54, bold: true, color: C.background1, breakLine: true } }, { text: "without it: no improvement", options: { fontSize: 18, color: C.accent3 } }], { x: 0.7, y: 5.1, w: 6.8, h: 1.5, isTextBox: true, margin: 0, valign: "top" });
[["Limits", "One task suite, one training run, simulation only"], ["Not shown", "That finding the exact patches matters"], ["Next", "Missing baselines, more seeds, whole-image version"]].forEach(([h, d], i) => {
  const y = 1.0 + i * 1.9;
  T(s, h, 8.4, y, 4.2, 0.4, { fontSize: 20, bold: true, color: C.accent3 });
  T(s, d, 8.4, y + 0.5, 4.2, 1.0, { color: C.background1 });
});

(async () => {
  await p.writeFile({ fileName: out }); await applyTheme(out, THEME);
  const md = ["# Slide script (8 minutes)", "", "Read it aloud with a timer at least twice. The same text is in the PowerPoint speaker notes.", "The speaker names are only a suggestion: each person should present what they really worked on.", ""];
  script.forEach((x, i) => md.push(`## Slide ${i + 1}: ${x.title}`, "", `**${x.time}** · suggested speaker: ${x.who}`, "", x.say.split("\n").join("\n\n"), ""));
  require("fs").writeFileSync(path.join(ROOT, "docs/SLIDE_SCRIPT.md"), md.join("\n"));
  const w = script.reduce((a, x) => a + x.say.split(/\s+/).length, 0); console.log("script words", w);
})();
