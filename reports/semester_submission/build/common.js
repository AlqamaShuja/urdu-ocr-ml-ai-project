// Shared document-building helpers for the semester-project chapters.
// Body: Times New Roman 12 pt, 1.5 line spacing, justified, A4, 1-inch margins.
// Citations are written in the text as {key} or {key1,key2}; they are numbered in
// order of first appearance (IEEE style) and the reference list is generated
// from that order, so a reference that is never cited is never listed.
const fs = require("fs");
const docx = require("docx");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType,
  BorderStyle, ShadingType, LevelFormat, AlignmentType, Footer, Header,
  PageNumber, Tab, TabStopType, PageBreak, VerticalAlign, HeadingLevel,
} = docx;

const FONT = "Times New Roman";
const BODY = 24;          // 12 pt
const SMALL = 20;         // 10 pt (tables)
const LINE = 360;         // 1.5 line spacing
const TEXT_WIDTH = 9026;  // A4 (11906) minus two 1-inch margins (2 x 1440)

function makeContext(refs) {
  const order = [];
  function number(key) {
    if (!refs[key]) throw new Error("Unknown reference key: " + key);
    let i = order.indexOf(key);
    if (i < 0) { order.push(key); i = order.length - 1; }
    return i + 1;
  }
  // Replace {a,b} with [1], [2]; leaves other text alone.
  function cite(text) {
    return text.replace(/\{([a-z0-9_]+(?:,[a-z0-9_]+)*)\}/g, (_, keys) =>
      keys.split(",").map((k) => "[" + number(k.trim()) + "]").join(", "));
  }
  return { refs, order, cite, number };
}

// Inline markup: **bold**, __italic__. Returns TextRun[].
function runs(text, base = {}) {
  const parts = text.split(/(\*\*[^*]+\*\*|__[^_]+__)/g).filter((s) => s.length);
  return parts.map((s) => {
    if (s.startsWith("**")) return new TextRun({ text: s.slice(2, -2), bold: true, ...base });
    if (s.startsWith("__")) return new TextRun({ text: s.slice(2, -2), italics: true, ...base });
    return new TextRun({ text: s, ...base });
  });
}

function para(ctx, text, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { line: LINE, after: 160, ...(opts.spacing || {}) },
    indent: opts.indent,
    keepNext: opts.keepNext,
    children: runs(ctx.cite(text), opts.run || {}),
  });
}

function h1(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
}
function h2(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
}
function h3(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(text)] });
}

let listInstance = 0;
function bullets(ctx, items) {
  return items.map((t) => new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: LINE, after: 80 },
    children: runs(ctx.cite(t)),
  }));
}
function numbered(ctx, items) {
  listInstance += 1;
  const inst = listInstance;
  return items.map((t) => new Paragraph({
    numbering: { reference: "numbers", level: 0, instance: inst },
    alignment: AlignmentType.JUSTIFIED,
    spacing: { line: LINE, after: 80 },
    children: runs(ctx.cite(t)),
  }));
}

function caption(ctx, text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    keepNext: true,
    spacing: { before: 200, after: 100, line: 276 },
    children: runs(ctx.cite(text), { bold: true, size: 22 }),
  });
}

const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: thin, bottom: thin, left: thin, right: thin };

function cell(ctx, text, width, opts = {}) {
  const lines = Array.isArray(text) ? text : [text];
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    borders,
    verticalAlign: VerticalAlign.CENTER,
    shading: opts.shade ? { type: ShadingType.CLEAR, fill: "D9D9D9", color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: lines.map((ln) => new Paragraph({
      alignment: opts.align || AlignmentType.LEFT,
      spacing: { line: 252, after: 0 },
      children: runs(ctx.cite(ln), { size: opts.size || SMALL, bold: !!opts.bold }),
    })),
  });
}

// headers: string[]; rows: string[][]; widths: number[] summing to TEXT_WIDTH
function table(ctx, headers, rows, widths, opts = {}) {
  const sum = widths.reduce((a, b) => a + b, 0);
  if (sum !== TEXT_WIDTH) throw new Error("Column widths sum to " + sum + ", expected " + TEXT_WIDTH);
  const head = new TableRow({
    tableHeader: true,
    children: headers.map((h, i) => cell(ctx, h, widths[i], { shade: true, bold: true, align: AlignmentType.CENTER, size: opts.size })),
  });
  const body = rows.map((r) => new TableRow({
    cantSplit: true,
    children: r.map((c, i) => cell(ctx, c, widths[i], { align: (opts.center || []).includes(i) ? AlignmentType.CENTER : AlignmentType.LEFT, size: opts.size })),
  }));
  return new Table({
    width: { size: TEXT_WIDTH, type: WidthType.DXA },
    columnWidths: widths,
    rows: [head, ...body],
  });
}

function spacer(after = 120) {
  return new Paragraph({ spacing: { after, line: 240 }, children: [] });
}

function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}

// Title block for a chapter submission.
function titleBlock(lines) {
  const out = [];
  out.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 120, line: 300 },
    children: [new TextRun({ text: lines.title, bold: true, size: 32 })],
  }));
  out.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 240, line: 300 },
    children: [new TextRun({ text: lines.subtitle, bold: true, size: 28 })],
  }));
  for (const l of lines.meta) {
    out.push(new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 40, line: 276 },
      children: runs(l, { size: 24 }),
    }));
  }
  out.push(new Paragraph({
    spacing: { before: 200, after: 240 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: "000000", space: 1 } },
    children: [],
  }));
  return out;
}

function referenceList(ctx) {
  const out = [h2("References")];
  ctx.order.forEach((key, i) => {
    out.push(new Paragraph({
      alignment: AlignmentType.LEFT,
      spacing: { line: 276, after: 120 },
      indent: { left: 720, hanging: 720 },
      tabStops: [{ type: TabStopType.LEFT, position: 720 }],
      children: [
        new TextRun({ text: "[" + (i + 1) + "]", size: 22 }),
        new TextRun({ children: [new Tab()], size: 22 }),
        ...runs(ctx.refs[key], { size: 22 }),
      ],
    }));
  });
  return out;
}

function buildDocument({ headerText, children }) {
  return new Document({
    creator: "Urdu OCR project",
    title: headerText,
    styles: {
      default: {
        document: { run: { font: FONT, size: BODY } },
        heading1: {
          run: { font: FONT, size: 32, bold: true },
          paragraph: { spacing: { before: 0, after: 240 }, keepNext: true, outlineLevel: 0 },
        },
        heading2: {
          run: { font: FONT, size: 28, bold: true },
          paragraph: { spacing: { before: 320, after: 160 }, keepNext: true, outlineLevel: 1 },
        },
        heading3: {
          run: { font: FONT, size: 24, bold: true, italics: true },
          paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 2 },
        },
      },
    },
    numbering: {
      config: [
        {
          reference: "bullets",
          levels: [{
            level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } },
          }],
        },
        {
          reference: "numbers",
          levels: [{
            level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 720, hanging: 360 } } },
          }],
        },
      ],
    },
    sections: [{
      properties: {
        page: {
          size: { width: 11906, height: 16838 }, // A4
          margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
        },
      },
      headers: {
        default: new Header({
          children: [new Paragraph({
            alignment: AlignmentType.RIGHT,
            border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "808080", space: 1 } },
            children: [new TextRun({ text: headerText, size: 18, italics: true, color: "555555" })],
          })],
        }),
      },
      footers: {
        default: new Footer({
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], size: 20 })],
          })],
        }),
      },
      children,
    }],
  });
}

async function save(doc, outPath) {
  const buf = await Packer.toBuffer(doc);
  fs.writeFileSync(outPath, buf);
  // Drop the ZIP's folder entries: Word has refused such files when opened
  // through a cloud service. Requires Python's zipfile (always available).
  const { execFileSync } = require("child_process");
  execFileSync("python", ["-c", [
    "import sys, zipfile, io",
    "p = sys.argv[1]",
    "src = zipfile.ZipFile(p)",
    "buf = io.BytesIO()",
    "dst = zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED)",
    "[dst.writestr(i, src.read(i.filename)) for i in src.infolist() if not i.filename.endswith('/')]",
    "dst.close(); src.close()",
    "open(p, 'wb').write(buf.getvalue())",
  ].join("\n"), outPath]);
  console.log("wrote", outPath, fs.statSync(outPath).size, "bytes");
}

module.exports = {
  docx, FONT, BODY, SMALL, LINE, TEXT_WIDTH, makeContext, runs, para, h1, h2, h3,
  bullets, numbered, caption, cell, table, spacer, pageBreak, titleBlock, referenceList,
  buildDocument, save, AlignmentType, Paragraph, TextRun, Table, TableRow, TableCell,
  WidthType, BorderStyle, ShadingType, VerticalAlign,
};
