// One page description -> both an editable .pptx (pptxgenjs) and an .html page printed to PDF by Chrome.
// Units are inches; colours are theme keys (dk1, lt1, dk2, lt2, accent1..6) or 6-digit hex.
const fs = require("fs"), path = require("path");
const ROOT = path.join(__dirname, "..");

function makeDoc(W, H, THEME) {
  const pages = [];
  let E = null;
  const hex = (c) => THEME.colors[c] || c;
  const page = (bg = "lt1", notes = "") => { E = []; pages.push({ bg, notes, E }); return pages.length; };
  const rect = (x, y, w, h, c, o = {}) => E.push({ k: "rect", x, y, w, h, c, r: o.r || 0, line: o.line, lw: o.lw || 3, fill: o.fill !== false });
  // t: string or array of paragraphs; a paragraph is a string or [[text, {b, c, i}], ...]
  const text = (t, x, y, w, h, o = {}) => E.push({ k: "text", t: Array.isArray(t) ? t : [t], x, y, w, h, s: 18, c: "dk1", ...o });
  const image = (f, x, y, w, h, alt) => E.push({ k: "img", f, x, y, w, h, alt });
  const video = (f, cover, x, y, w, h) => E.push({ k: "video", f, cover, x, y, w, h });
  const table = (rows, x, y, colW, o = {}) => E.push({ k: "table", rows, x, y, colW, rowH: o.rowH || 0.42, s: o.s || 14, head: o.head || "dk2" });
  // Bar chart drawn with shapes. series: [{name, c, v: []}]; values in %.
  function bars(x, y, w, h, labels, series, o = {}) {
    const base = y + h - (o.legend === false ? 0.5 : 0.95), top = y + 0.45, g = w / labels.length, bw = (g * 0.8) / series.length, ls = o.ls || 14;
    labels.forEach((l, i) => {
      series.forEach((q, j) => {
        const hh = Math.max(0.02, ((base - top) * q.v[i]) / 100), bx = x + i * g + g * 0.1 + j * bw;
        rect(bx, base - hh, bw * 0.9, hh, q.c);
        text(o.d ? q.v[i].toFixed(1) : String(Math.round(q.v[i])), bx - 0.3, base - hh - (o.vs || 18) / 52, bw * 0.9 + 0.6, (o.vs || 18) / 50, { s: o.vs || 18, b: true, a: "center" });
      });
      text(l, x + i * g, base + 0.08, g, ls / 40, { s: ls, a: "center" });
    });
    rect(x, base, w, 0.02, "accent4");
    if (o.legend === false) return;
    let lx = x + 0.05;
    series.forEach((q) => { rect(lx, base + 0.53, ls / 60, ls / 60, q.c); text(q.name, lx + ls / 45, base + 0.5, 6, ls / 40, { s: ls }); lx += ls / 45 + q.name.length * ls * 0.0078 + 0.4; });
  }
  const paras = (e) => e.t.map((p) => (typeof p === "string" ? [[p, {}]] : p));
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");

  function toHtml(file, title) {
    const rel = (f) => path.relative(path.dirname(file), path.join(ROOT, f));
    const el = (e) => {
      const box = `left:${e.x}in;top:${e.y}in;width:${e.w}in;height:${e.h}in;`;
      if (e.k === "rect") return `<div style="${box}${e.fill ? `background:#${hex(e.c)};` : ""}border-radius:${e.r}in;${e.line ? `border:${e.lw}pt solid #${hex(e.line)};` : ""}"></div>`;
      if (e.k === "img") return `<img alt="${esc(e.alt)}" src="${rel(e.f)}" style="${box}object-fit:contain">`;
      if (e.k === "video") return `<img alt="Demo video" src="${rel(e.cover)}" style="${box}object-fit:contain"><div style="left:${e.x + e.w / 2 - 0.5}in;top:${e.y + e.h / 2 - 0.5}in;width:1in;height:1in;border-radius:50%;background:rgba(5,22,78,.8);color:#fff;font-size:34pt;text-align:center;line-height:1in">&#9654;</div>`;
      if (e.k === "table") {
        const tw = e.colW.reduce((a, b) => a + b, 0);
        return `<table style="left:${e.x}in;top:${e.y}in;width:${tw}in;font-size:${e.s}pt">` + e.rows.map((r, i) => "<tr>" + r.map((c, j) => {
          const t = typeof c === "string" ? { text: c } : c;
          return `<td style="width:${e.colW[j]}in;height:${e.rowH}in;${i ? "" : `background:#${hex(e.head)};color:#fff;font-weight:700;`}${t.b ? "font-weight:700;" : ""}${t.fill ? `background:#${hex(t.fill)};` : ""}">${esc(t.text)}</td>`;
        }).join("") + "</tr>").join("") + "</table>";
      }
      return `<div style="${box}font-size:${e.s}pt;color:#${hex(e.c)};text-align:${e.a || "left"};font-weight:${e.b ? 700 : 400};${e.i ? "font-style:italic;" : ""}display:flex;flex-direction:column;justify-content:${{ m: "center", b: "flex-end" }[e.v] || "flex-start"}">` +
        paras(e).map((p, i) => `<p style="margin-top:${i ? (e.sp ?? e.s * 0.45) : 0}pt">` + p.map(([t, o]) => { const st = (o.c ? `color:#${hex(o.c)};` : "") + (o.b ? "font-weight:700;" : "") + (o.i ? "font-style:italic;" : ""); return st ? `<span style="${st}">${esc(t)}</span>` : esc(t); }).join("") + "</p>").join("") + "</div>";
    };
    const css = `@page{size:${W}in ${H}in;margin:0}*{box-sizing:border-box}body{margin:0;font-family:Arial,Helvetica,sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}.pg{position:relative;width:${W}in;height:${H - 0.01}in;overflow:hidden;break-after:page}.pg>*{position:absolute}p{margin:0;line-height:1.18}table{border-collapse:collapse}td{border:1px solid #B4BCCB;padding:0 8px;vertical-align:middle;color:#0B1230}`;
    fs.writeFileSync(file, `<!doctype html><html lang="en"><meta charset="utf-8"><title>${esc(title)}</title><style>${css}</style>` + pages.map((p) => `<section class="pg" style="background:#${hex(p.bg)}">${p.E.map(el).join("\n")}</section>`).join("\n") + "</html>");
  }

  async function toPptx(file, title, applyTheme) {
    const pptxgen = require("pptxgenjs"), p = new pptxgen();
    const map = { dk1: "text1", lt1: "background1", dk2: "text2", lt2: "background2" };
    const col = (c) => (THEME.colors[c] ? p.SchemeColor[map[c] || c] : c);
    p.defineLayout({ name: "L", width: W, height: H }); p.layout = "L"; p.title = title;
    p.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
    for (const pg of pages) {
      const s = p.addSlide();
      s.background = { color: col(pg.bg) };
      if (pg.notes) s.addNotes(pg.notes);
      for (const e of pg.E) {
        const pos = { x: e.x, y: e.y, w: e.w, h: e.h };
        if (e.k === "rect") s.addShape(e.r ? p.shapes.ROUNDED_RECTANGLE : p.shapes.RECTANGLE, { ...pos, fill: e.fill ? { color: col(e.c) } : { type: "none" }, ...(e.line ? { line: { color: col(e.line), width: e.lw } } : { line: { type: "none" } }), ...(e.r ? { rectRadius: e.r } : {}) });
        else if (e.k === "img") s.addImage({ ...pos, path: path.join(ROOT, e.f), altText: e.alt, sizing: { type: "contain", w: e.w, h: e.h } });
        else if (e.k === "video") s.addMedia({ ...pos, type: "video", path: path.join(ROOT, e.f), cover: "image/png;base64," + fs.readFileSync(path.join(ROOT, e.cover)).toString("base64") });
        else if (e.k === "table") s.addTable(e.rows.map((r, i) => r.map((c) => { const t = typeof c === "string" ? { text: c } : c; return { text: t.text, options: i ? { bold: !!t.b, ...(t.fill ? { fill: { color: col(t.fill) } } : {}) } : { bold: true, color: col("lt1"), fill: { color: col(e.head) } } }; })),
          { x: e.x, y: e.y, colW: e.colW, rowH: e.rowH, fontSize: e.s, color: col("dk1"), valign: "middle", border: { type: "solid", pt: 0.75, color: "B4BCCB" }, margin: [0, 0.08, 0, 0.08] });
        else {
          const ps = paras(e), runs = [];
          ps.forEach((q, i) => q.forEach(([t, o], j) => runs.push({ text: t, options: { bold: !!(e.b || o.b), italic: !!(e.i || o.i), ...(o.c ? { color: col(o.c) } : {}), ...(j === q.length - 1 && i < ps.length - 1 ? { breakLine: true } : {}), paraSpaceAfter: i < ps.length - 1 ? (e.sp ?? e.s * 0.45) : 0 } })));
          s.addText(runs, { ...pos, isTextBox: true, margin: 0, fontSize: e.s, color: col(e.c), align: e.a || "left", valign: { m: "middle", b: "bottom" }[e.v] || "top", lineSpacingMultiple: 1.0 });
        }
      }
    }
    await p.writeFile({ fileName: file });
    if (applyTheme) await applyTheme(file, THEME);
  }
  return { page, rect, text, image, video, table, bars, toHtml, toPptx, pages };
}
module.exports = { makeDoc, ROOT };
