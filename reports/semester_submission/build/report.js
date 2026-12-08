// Builds the semester-project Report as a .docx, covering the work done so far
// (both CRNN baselines). Structure follows the instructor's outline:
// Introduction (Overview), Background, Methodology (data, algorithm, implementation),
// Experiments/Results, Comparison, Conclusion.
// Usage: node report.js <output.docx> <repo-root>
const fs = require("fs");
const path = require("path");
const C = require("./common");
const refs = require("./references");
const { Paragraph, TextRun, Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType, VerticalAlign, AlignmentType } = C;
const { ImageRun } = C.docx;

const ctx = C.makeContext(refs);
const out = process.argv[2] || path.join(__dirname, "Project_Report.docx");
const REPO = process.argv[3] || path.resolve(__dirname, "..", "..", "..");

const TITLE = "Comparative Evaluation of CRNN and Fine-Tuned Vision-Language Models for Printed and Handwritten Urdu Text Recognition";

// ---------- helpers for Urdu text and images ----------
function urduRun(text, size = 28) {
  return new TextRun({
    text, size, sizeComplexScript: size, rightToLeft: true,
    font: { name: "Times New Roman", cs: "Times New Roman", hint: "cs" },
  });
}
function urduPara(text, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.CENTER,
    bidirectional: true,
    spacing: { line: 300, after: opts.after === undefined ? 60 : opts.after },
    children: [urduRun(text, opts.size || 28)],
  });
}
function figure(imgPath, widthPx) {
  const buf = fs.readFileSync(imgPath);
  // Read JPEG dimensions from the SOF marker to keep the aspect ratio.
  let i = 2, w = 0, h = 0;
  while (i < buf.length) {
    if (buf[i] !== 0xff) { i++; continue; }
    const marker = buf[i + 1];
    if (marker >= 0xc0 && marker <= 0xc3) { h = buf.readUInt16BE(i + 5); w = buf.readUInt16BE(i + 7); break; }
    i += 2 + buf.readUInt16BE(i + 2);
  }
  const heightPx = Math.round(widthPx * h / w);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: "jpg", data: buf, transformation: { width: widthPx, height: heightPx } })],
  });
}
function pngFigure(imgPath, widthPx) {
  const buf = fs.readFileSync(imgPath);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); // PNG IHDR
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 60 },
    keepNext: true,
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) } })],
  });
}
// A table whose last two columns hold Urdu text (reference / prediction).
function urduPairTable(headers, rows, widths) {
  const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
  const borders = { top: thin, bottom: thin, left: thin, right: thin };
  const mk = (children, width, shade) => new TableCell({
    width: { size: width, type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.CENTER,
    shading: shade ? { type: ShadingType.CLEAR, fill: "D9D9D9", color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 }, children,
  });
  const head = new TableRow({ tableHeader: true, children: headers.map((t, i) => mk([new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [new TextRun({ text: t, bold: true, size: C.SMALL })] })], widths[i], true)) });
  const body = rows.map((r) => new TableRow({ cantSplit: true, children: r.map((t, i) => i === 0
    ? mk([new Paragraph({ spacing: { after: 0 }, children: [new TextRun({ text: t, size: C.SMALL })] })], widths[i])
    : mk([urduPara(t, { align: AlignmentType.RIGHT, size: 26, after: 0 })], widths[i])) }));
  return new Table({ width: { size: C.TEXT_WIDTH, type: WidthType.DXA }, columnWidths: widths, rows: [head, ...body] });
}

// Urdu letter-form table for Section 1.2 (needs right-to-left runs).
function urduCell(text, width, opts = {}) {
  const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    borders: { top: thin, bottom: thin, left: thin, right: thin },
    verticalAlign: VerticalAlign.CENTER,
    shading: opts.shade ? { type: ShadingType.CLEAR, fill: "D9D9D9", color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      bidirectional: !!opts.rtl,
      spacing: { line: 276, after: 0 },
      children: [new TextRun({
        text, bold: !!opts.bold, size: opts.rtl ? 32 : C.SMALL, sizeComplexScript: 32,
        rightToLeft: !!opts.rtl,
        font: { name: "Times New Roman", cs: "Times New Roman", hint: opts.rtl ? "cs" : undefined },
      })],
    })],
  });
}
function letterFormTable() {
  const w = [1806, 1805, 1805, 1805, 1805];
  const head = new TableRow({ tableHeader: true, children: [
    urduCell("Letter (name)", w[0], { shade: true, bold: true }),
    urduCell("Isolated", w[1], { shade: true, bold: true }),
    urduCell("Initial", w[2], { shade: true, bold: true }),
    urduCell("Medial", w[3], { shade: true, bold: true }),
    urduCell("Final", w[4], { shade: true, bold: true }),
  ]});
  // Tatweel (U+0640) forces the joined form of each letter.
  const rows = [
    ["bay (b)", "ب", "بـ", "ـبـ", "ـب"],
    ["jeem (j)", "ج", "جـ", "ـجـ", "ـج"],
    ["seen (s)", "س", "سـ", "ـسـ", "ـس"],
    ["ain (ʻ)", "ع", "عـ", "ـعـ", "ـع"],
    ["hay (h)", "ہ", "ہـ", "ـہـ", "ـہ"],
  ].map((r) => new TableRow({ cantSplit: true, children: [
    urduCell(r[0], w[0]),
    urduCell(r[1], w[1], { rtl: true }),
    urduCell(r[2], w[2], { rtl: true }),
    urduCell(r[3], w[3], { rtl: true }),
    urduCell(r[4], w[4], { rtl: true }),
  ]}));
  return new Table({ width: { size: C.TEXT_WIDTH, type: WidthType.DXA }, columnWidths: w, rows: [head, ...rows] });
}

// ---------- content ----------
const children = [];
const add = (...items) => items.forEach((i) => Array.isArray(i) ? children.push(...i) : children.push(i));

add(C.titleBlock({
  title: TITLE,
  subtitle: "Semester Project Report",
  meta: [
    "Progress report: shared evaluation protocol and both CRNN baselines completed",
    "Master of Science in Machine Learning and Artificial Intelligence",
    "Pakistan Navy Engineering College (PNEC), National University of Sciences and Technology (NUST)",
    "Submitted by: Alqama Bin Shuja        Registration Id: 583270",
    "Supervisor: ____________________",
    "November 2026",
  ],
}));

// ===== 1. Introduction =====
add(C.h1("1. Introduction"));

add(C.h2("1.1 Background and Motivation"));
add(C.para(ctx,
  "Optical character recognition (OCR) converts an image of text into a machine-readable string of characters. For any language it is a gateway technology: without it, scanned books, archived newspapers, filled-in forms, examination scripts and historical manuscripts remain pictures that cannot be searched, indexed, translated, read aloud by a screen reader, or used to build the large text corpora on which modern language technology depends. Urdu is the national language of Pakistan and one of the scheduled languages of India, with a user base of more than two hundred million people {zia2022}. It carries a substantial written heritage, from classical poetry to legal, educational, journalistic and administrative records, and a large part of that heritage exists only on paper or as scanned page images. Dependable Urdu text recognition is therefore a precondition for digital libraries, accessibility tools, document-processing automation and Urdu natural language processing."));
add(C.para(ctx,
  "Despite this importance, Urdu recognition remains well behind the level reached for Latin-script languages, for reasons rooted in the writing system itself. Urdu is normally written and printed in Nastaliq, a calligraphic style of the Perso-Arabic script that is considerably more complex than the Naskh style used for most Arabic printing {naz2014,rahman2023}. Section 1.2 describes these difficulties; the point here is that Urdu OCR is not solved by re-using an English or Arabic engine, and that the choice of recognition model matters more for Urdu than for scripts whose characters sit in a row on a straight baseline."));
add(C.para(ctx,
  "Two technical paradigms are now available for building a recognizer. The first is the dedicated sequence recognizer trained from scratch on labelled line images. Its canonical form is the Convolutional Recurrent Neural Network (CRNN) trained with Connectionist Temporal Classification (CTC) {shi2017,graves2006}. A convolutional front-end turns the line image into a left-to-right sequence of feature vectors, a bidirectional recurrent layer models context along that sequence, and the CTC objective learns the alignment between frames and characters without any character-level segmentation. This family has dominated Urdu recognition research for a decade {ulhasan2013,naz2017,jain2017,rahman2023}. It is compact, typically a few million parameters, it is fast, and it requires no pre-training. It has, however, no linguistic knowledge beyond what it absorbs from the training transcriptions, and it is tied to a fixed character vocabulary decided before training."));
add(C.para(ctx,
  "The second paradigm is the pre-trained vision-language model (VLM). Models such as Qwen2.5-VL {bai2025} couple a vision encoder with a large language model and are trained on web-scale image–text data, which gives them the ability to read text in images as one of many general capabilities. They can be adapted to a new task with parameter-efficient fine-tuning (PEFT) methods such as Low-Rank Adaptation (LoRA) {hu2022}, which trains a small set of additional weights while the original model stays frozen, and with weight quantization {dettmers2023}, which brings a model of several billion parameters within the memory of a single free-tier GPU. Benchmark studies show that current VLMs read English and Chinese well but are markedly weaker on other languages and scripts {yang2025,liu2024}, and the first studies on Urdu report mixed zero-shot results {yaqoob2026,arif2025}. Whether a small, parameter-efficiently fine-tuned VLM can match or beat a purpose-built CRNN on Urdu, and at what computational cost, is an open question. Answering it in a controlled way is the purpose of this project."));

add(C.h2("1.2 The Urdu Script and Why It Is Hard to Recognize"));
add(C.para(ctx,
  "The Urdu alphabet extends the Arabic and Persian alphabets with letters for retroflex and aspirated sounds, and it is written from right to left. Several properties of the Nastaliq style combine to make automatic recognition difficult {naz2014,rahman2023}:"));
add(C.bullets(ctx, [
  "**Cursive, context-dependent letter shapes.** Letters join within a word and each letter takes a different shape depending on whether it stands alone or at the beginning, middle or end of a connected group (Table 1). A recognizer must therefore learn several visual forms for one character.",
  "**Diagonal flow and no fixed baseline.** Connected groups of letters, called ligatures, slope downward from upper right to lower left. Successive ligatures stack vertically and overlap horizontally, so the simple vertical-projection methods that separate characters in Latin or Naskh text fail on Nastaliq.",
  "**Dots and diacritics carry meaning.** Many letters differ only in the number and position of their dots, and calligraphic convention moves these marks to avoid collisions, so a mark may sit far from the letter it belongs to.",
  "**A very large ligature inventory.** Because letters fuse into shapes that are not simple concatenations of their parts, the number of distinct ligature shapes is very large. Ligature-level classification was long considered impractical, which drove the field towards segmentation-free line recognition {naz2014,sabbour2013}.",
  "**Mixed writing direction.** The text runs right to left, but numerals and embedded Latin fragments run left to right. Transcriptions are stored in logical order while the image shows visual order, and a recognizer that scans the image from left to right meets the end of the sentence first.",
]));
add(C.caption(ctx, "Table 1: Context-dependent forms of five Urdu letters (joined forms shown with a connecting stroke)."));
add(letterFormTable());
add(C.spacer());
add(C.para(ctx,
  "Handwriting adds a further layer of variation on top of all of this: slant, size, spacing, pen pressure and personal letter shapes differ from writer to writer, and the handwritten corpus used in this project was produced by roughly one thousand different writers {zenodo2021}. Real printed material brings its own difficulties: the printed corpus consists of scans of old books with grey paper, bleed-through, uneven lighting and many type sizes {rahman2023}. Finally, both corpora document some label noise in their transcriptions, which means that no recognizer can reach zero error on them and that very small differences between models are not meaningful. These facts shape the experimental design described in Section 1.6 and Section 3."));

add(C.h2("1.3 Problem Statement"));
add(C.para(ctx,
  "Given an image of a single line of Urdu text, printed or handwritten, the task is to produce its Unicode transcription in logical reading order. Two very different model families can perform this task. A CRNN with CTC is small, fast and purpose-built, but it learns only from the transcriptions it is shown. A pre-trained VLM brings broad visual and linguistic knowledge and can be adapted cheaply with PEFT, but it is far larger, slower, and its ability on Urdu Nastaliq is unproven."));
add(C.para(ctx,
  "Published results do not settle the question. Urdu recognition papers use different datasets, different text normalization, different metrics (character recognition rate in one paper, character error rate in another), and different decoding aids such as n-gram language models, so their numbers cannot be placed side by side {neudecker2021,baek2019}. The recent studies that do evaluate VLMs on Urdu use either closed commercial models or zero-shot prompting without fine-tuning {yaqoob2026,arif2025}, and none of them trains a CRNN on the same data for a direct comparison. **There is, to the author’s knowledge, no controlled, like-for-like comparison of a CRNN+CTC baseline and a parameter-efficiently fine-tuned open-weights VLM on Urdu text recognition, evaluated on identical examples with identical normalization and metric code, and reported separately for printed and handwritten text.** This project fills that gap under the realistic constraint of free-tier GPU compute."));

add(C.h2("1.4 Research Questions"));
add(C.para(ctx, "The project is organized around the following questions. No winner is assumed in advance."));
add(C.numbered(ctx, [
  "**RQ1 (printed).** On real printed Urdu text lines (UTRSet-Real), how does a CRNN+CTC baseline trained from scratch compare with a small VLM fine-tuned with LoRA, in character error rate (CER) and word error rate (WER), when both are evaluated on the same test lines with the same normalization and the same metric code?",
  "**RQ2 (handwritten).** How do the same two models compare on handwritten Urdu text lines (NUST-UHWR) under the same protocol?",
  "**RQ3 (value of fine-tuning).** How much does parameter-efficient fine-tuning improve the VLM over its zero-shot behaviour on each domain, with the two results labelled and reported separately?",
  "**RQ4 (cost).** What are the practical trade-offs between the two approaches in parameter count, inference latency at batch size one, peak GPU memory and training time, measured on the same device class?",
  "**RQ5 (error behaviour).** How do the two model families differ in the kinds of errors they make, that is, in their substitution, deletion and insertion profiles, and in their sensitivity to Unicode normalization?",
]));

add(C.h2("1.5 Objectives"));
add(C.para(ctx, "To answer these questions the project has the following objectives:"));
add(C.numbered(ctx, [
  "Build one shared evaluation protocol: a single Unicode normalizer and a single corpus-level CER/WER implementation with substitution, deletion and insertion counts, covered by automated tests, and used to score every model in the study.",
  "Obtain, verify and audit one printed and one handwritten Urdu line-level dataset from their official sources; record licences, counts, splits and every exclusion with its reason.",
  "Implement, train and evaluate a CRNN+CTC baseline for each domain with greedy decoding and no external language model.",
  "Verify the feasibility of a candidate small VLM on the available hardware; measure its zero-shot behaviour; fine-tune it with LoRA or QLoRA on exactly the same training and validation splits; evaluate on the test split once, after model selection is complete.",
  "Compare the models within each domain on accuracy and on cost, with latency and memory measured on the same device class for both.",
  "Document threats to validity, including label noise in the corpora, the in-domain nature of the reported figures, and the differences in capability (such as full-page reading) that the line-level protocol deliberately holds constant.",
]));

add(C.h2("1.6 Scope and Delimitations"));
add(C.para(ctx, "The study is deliberately narrow so that its comparison is controlled. The following boundaries apply."));
add(C.bullets(ctx, [
  "**Line-level recognition only.** Both models receive one pre-segmented text line and return its transcription. Page layout analysis and text-line segmentation are separate stages and are out of scope. A VLM can in principle read a whole page without a segmentation stage; that capability is discussed as a qualitative difference but is kept out of the quantitative comparison, because segmentation errors would otherwise be confused with reading errors.",
  "**Two datasets, two domains, compared within domain only.** The printed domain uses UTRSet-Real {rahman2023}, 11,161 real scanned book lines released under CC BY-NC-SA 4.0 for academic use. The handwritten domain uses NUST-UHWR {zenodo2021}, 10,606 handwritten lines released under CC BY 4.0. Printed and handwritten figures are never averaged, pooled or compared with each other: they are different corpora with different writers, noise and test-set sizes.",
  "**Identical data on both sides.** Both models read the same manifest files, the same training, validation and test splits, and the same exclusions. No synthetic or additional data is given to one model and withheld from the other.",
  "**No external language model on one side.** The CRNN uses greedy CTC decoding without a language model because the VLM already contains one; adding a beam-search language model to the CRNN alone would measure language modelling, not reading.",
  "**Zero-shot and fine-tuned VLM results are reported as separate rows,** and prompt-only inference is never described as fine-tuning. Any prompt choice is made on validation data only.",
  "**Compute budget.** All training runs on the free tier of Google Colab, typically a Tesla T4 with about 15 GB of memory and no bfloat16 support. The local machine has a 2 GB Quadro M620 and is used only for CPU-side development. This budget rules out full fine-tuning of a VLM and dictates a small model, 4-bit quantization and LoRA adapters.",
  "**Not in scope.** Deployment, a user-facing application, other languages, speech, and the recognition of full pages or photographs taken with a phone camera. The reported error rates are in-domain figures for the two corpora and are not claimed to transfer to arbitrary documents.",
]));

add(C.h2("1.7 Significance of the Study"));
add(C.para(ctx,
  "**Practical significance.** Institutions in Pakistan that digitize Urdu material, such as libraries, archives, newspapers, courts and examination boards, face a concrete choice between a small specialist model they can train and run cheaply and a large general model that promises more but costs more. This study gives them evidence collected under equal conditions: how much accuracy each approach delivers on real printed and handwritten lines, and what each costs in memory, time and hardware."));
add(C.para(ctx,
  "**Methodological significance.** The project contributes a reusable fair-comparison protocol for Urdu recognition: shared normalization, corpus-level CER and WER with error-type counts, documented exclusions, by-book validation splitting for the printed corpus, and a rule that both models are scored by the same code. It also documents pitfalls that are specific to right-to-left scripts and generative models, including the interaction between CTC’s monotonic alignment and a right-to-left image, and the fact that a generative model may emit a ligature as its component letters while the ground truth stores a single presentation-form code point, so that scoring without Unicode compatibility normalization {unicode_uax15} would penalize a correct reading."));
add(C.para(ctx,
  "**Contribution to the data community.** The dataset audits performed for this project record label conflicts and duplicate images that are not documented in the official releases. Reporting them, rather than silently removing them, helps future users of these corpora interpret their own results."));

add(C.h2("1.8 Overview of the Work and Structure of This Report"));
add(C.para(ctx,
  "The study is a controlled comparative experiment with four experiment groups (Table 2). The two models are varied; the data, splits, normalization and metric code are held constant within each domain. Model selection uses the validation split only, and the test split is evaluated once per model, after selection is final. **This report covers what has been completed:** the datasets and their audits, the shared evaluation protocol, and the two CRNN baselines, which are experiment groups 1 and 3. Both have been trained on a Google Colab Tesla T4 and evaluated once on their official test splits. The VLM groups are the next phase and are described only as a plan. All training and evaluation ran on the free tier of Google Colab; the local machine has a 2 GB GPU and was used for development on CPU only."));
add(C.caption(ctx, "Table 2: The four experiment groups and their status."));
add(C.table(ctx,
  ["Group", "Model", "Domain", "Dataset", "Status"],
  [
    ["1", "CRNN + CTC", "Printed", "UTRSet-Real", "Complete: test CER 0.1002, WER 0.3908"],
    ["2", "VLM, zero-shot and LoRA fine-tuned", "Printed", "UTRSet-Real", "Next phase"],
    ["3", "CRNN + CTC", "Handwritten", "NUST-UHWR", "Complete: test CER 0.1068, WER 0.3829"],
    ["4", "VLM, zero-shot and LoRA fine-tuned", "Handwritten", "NUST-UHWR", "Next phase"],
  ],
  [800, 2800, 1400, 1500, 2526], { center: [0, 2] }));
add(C.spacer());
add(C.para(ctx,
  "**Main results so far.** On the 2,096-line printed test split the CRNN reaches a character error rate (CER) of 0.1002 and a word error rate (WER) of 0.3908. On the 1,061-line handwritten test split it reaches CER 0.1068 and WER 0.3829. Both use greedy CTC decoding with no language model, by design, because the VLM they will be compared with contains a language model already. The two figures come from different corpora and are not a comparison with each other. The most consequential finding of the work so far is methodological: because Urdu runs right to left and CTC aligns monotonically, the line image must be mirrored before a left-to-right CNN reads it; without this the model never learned to read at all."));
add(C.para(ctx,
  "**Structure of this report.** Section 2 gives the background needed to follow the method; a separate literature review document surveys the prior work in detail. Section 3 describes the data and their sources, the recognition algorithm, and the implementation. Section 4 reports the experiments: the sanity checks, the diagnosis of a training plateau that turned out to be a reading-direction problem, the final training runs, the test results and the error analysis. Section 5 places the two baselines side by side, relates them to published results on the same corpora, and sets out the planned comparison with the VLM. Section 6 concludes with the limitations and the next steps."));

// ===== 2. Background =====
add(C.h1("2. Background"));
add(C.para(ctx,
  "A separate literature review document accompanies this report and surveys the field in detail. This section gives only the background needed to follow the methodology."));
add(C.para(ctx,
  "**Segmentation-free recognition.** Because Nastaliq ligatures join, slope and overlap with no fixed baseline (Section 1.2), the projection-based segmentation that works for Latin and Naskh text fails, and the field moved early to segmentation-free line recognition {sabbour2013,ulhasan2013}. Nastaliq also needs more vertical resolution than Latin text, because the dots that distinguish letters disappear when a line is shrunk {rahman2023}."));
add(C.para(ctx,
  "**The CRNN with CTC.** A convolutional network converts a fixed-height line image into a sequence of feature vectors, one per horizontal position; a bidirectional LSTM {hochreiter1997} models context along the sequence; and a CTC output layer {graves2006} scores each frame over the character set plus a blank. CTC sums over all frame labellings that collapse to the target string, so the network learns from images and transcriptions alone, without character boxes. This architecture {shi2017} and its predecessors have dominated Urdu recognition for a decade, from BLSTM networks on the synthetic UPTI corpus {ulhasan2013} through convolutional–recursive networks {naz2017} and CNN–RNN hybrids trained on rendered text {jain2017} to UTRNet, a high-resolution CNN–RNN that also released the real printed corpus used here {rahman2023}. For handwriting, the NUST-UHWR corpus was introduced together with a CNN–RNN model that uses n-gram language modelling at decoding time {zia2022}, and later work has moved to conv-transformer models {riaz2022}."));
add(C.para(ctx,
  "**Vision-language models.** Models such as Qwen2.5-VL {bai2025} pair a vision encoder with a large language model and read text in images as one of many general abilities. Benchmarks show them strong on English and Chinese and markedly weaker on other scripts {yang2025,liu2024}; the first Urdu studies find commercial VLMs competitive zero-shot on handwriting {yaqoob2026} and in-domain fine-tuning helpful on newspapers {arif2025}, but none compares an open-weights fine-tuned VLM with a CRNN trained on the same data. Low-Rank Adaptation {hu2022} and 4-bit quantization {dettmers2023} are what make fine-tuning such a model feasible on a free-tier GPU."));
add(C.para(ctx,
  "**Why a shared protocol matters.** Published Urdu results use different metrics, normalizations, splits and decoding aids, so they cannot be placed side by side {neudecker2021,baek2019}. The comparison in this project is therefore built on one normalizer and one metric implementation applied to both models, decided before any test result was seen."));

// ===== 3. Methodology =====
add(C.h1("3. Methodology"));
add(C.h2("3.1 Data"));
add(C.h3("3.1.1 Sources and licences"));
add(C.para(ctx,
  "Two public, line-level corpora were selected after their official pages were verified. **UTRSet-Real** {rahman2023,utrnet_repo} is the printed corpus: 11,161 text lines cropped from real scans of Urdu books, released by the UTRNet project under the CC BY-NC-SA 4.0 licence for academic, non-commercial use, which requires citing the paper and passing the licence on to derivatives, including trained weights. The archive (211,701,799 bytes) was checksum-verified (MD5 38992ee7031c39bd61755ffc60aaf992). **NUST-UHWR** {zenodo2021,zia2022} is the handwritten corpus: 10,606 grayscale line images from about one thousand writers across seven text domains, released on Zenodo under CC BY 4.0. The archive (158,934,492 bytes) was checksum-verified against the record (MD5 e367ff83c147671f4ae569bc63480af9). The record asks that the dataset not be used to identify writers; the project performs text recognition only. Figure 1 shows one line from each corpus."));
add(figure(path.join(REPO, "data/raw/utrset_real/UTRSet-Real/train/test/010_005_22.jpg"), 560));
add(urduPara("کے ترقی پسند صاحبان عقل و فہم اس تسلی بخش خیال کے عادی"));
add(figure(path.join(REPO, "data/raw/nust_uhwr/UHWR/Dataset/images/07955.jpg"), 560));
add(urduPara("کے والدین کے گناہ بخش دئیے جائیں گے اور فرشتوں سے کہا جائے گا"));
add(C.caption(ctx, "Figure 1: One training line from each corpus with its transcription. Top: UTRSet-Real (printed, 1305 × 61 px, image 010_005_22). Bottom: NUST-UHWR (handwritten, 1027 × 64 px, image 07955)."));
add(C.spacer());
add(C.h3("3.1.2 Audits, splits and exclusions"));
add(C.para(ctx,
  "Each archive was audited on disk against the figures stated on its official page, and every discrepancy was recorded rather than silently resolved. Table 3 summarizes the resulting splits. The counts below are the ones used in every experiment."));
add(C.caption(ctx, "Table 3: Datasets as used, after audit. Test splits are the official ones, untouched."));
add(C.table(ctx,
  ["", "UTRSet-Real (printed)", "NUST-UHWR (handwritten)"],
  [
    ["Images in archive", "11,161", "10,606"],
    ["Image height", "natural scan size, 322 distinct heights; resized to 64 px", "all exactly 64 px"],
    ["Width range (px)", "34 – 2,356", "200 – 2,170"],
    ["Official splits", "train 9,065 / test 2,096; no validation split", "train 8,483 / val 1,061 / test 1,061 (manifests)"],
    ["Validation split", "carved from train by book: 12 of 108 books, seed 42, 986 lines", "official"],
    ["Exclusions", "10 train records too narrow at height 64 to give CTC enough frames; 5 of them are block or page crops, not lines", "03598.jpg: on disk but in no manifest, no label. 04745.jpg (val): byte-identical to train image 04746.jpg with a different label"],
    ["**Used: train / val / test**", "**8,069 / 986 / 2,096 = 11,151**", "**8,483 / 1,060 / 1,061 = 10,604**"],
    ["Characters (train) / CTC outputs", "151 / 152", "109 / 110"],
    ["Characters only in val or test", "0", "0"],
    ["Pixel mean / std (train)", "0.570364 / 0.195030 (grey book paper)", "0.953208 / 0.186242 (white paper)"],
    ["Padding value", "0.714 (modal pixel)", "1.0 (white)"],
    ["Identical transcriptions across splits", "30 train/test, mostly bare numerals", "83 train/val, 84 train/test, 8 val/test"],
  ],
  [2426, 3300, 3300]));
add(C.spacer());
add(C.para(ctx,
  "Three audit findings deserve comment. First, the UTRSet-Real ground-truth files are not reliably tab-separated: 18 training lines use a space and 12 labels contain a stray tab, so a naive tab split silently mis-parses 30 records; the loader instead takes the file name as the first whitespace-delimited token and reads all 11,161 records. Second, the validation split for UTRSet-Real is carved by book, never by line, because lines from one page share a scan and a typeface and a line-level split would make validation optimistic; the authors themselves split train from test by book, with no book in both. Third, in NUST-UHWR the images 04745.jpg and 04746.jpg are byte-identical yet carry different transcriptions in different splits; visual inspection showed the image matches the training label, so the validation record was dropped. This closed a train/validation leak and removed a mislabelled record. The test splits of both corpora are untouched, so every reported test figure is over the full official split."));
add(C.h3("3.1.3 Text normalization and vocabulary"));
add(C.para(ctx,
  "Both models are scored on normalized text, with the raw score reported alongside as a stricter secondary figure. The normalizer applies Unicode NFKC {unicode_uax15}, which expands Arabic Presentation Forms (single code points for whole ligatures) into their letters, and then folds Arabic letter variants to their Urdu forms. The folding decision was taken from frequency counts over the 554,720 characters of the handwritten corpus (Table 4): in each pair the Arabic form is a rounding error beside the Urdu form, which is the signature of annotator keyboard inconsistency, not a distinction the writers made on paper. Diacritics are kept (878 characters, 0.16%), and digits are not folded, because ASCII and Arabic-Indic digits look different on the page and reading one as the other is a genuine error. Genuine Urdu letters (آ ؤ ئ ھ ے) are never folded. NFKC matters more for the VLM than for the CRNN: a generative model will spell out a ligature such as U+FDFA as its letters, and without NFKC a correct reading would be scored wrong."));
add(C.caption(ctx, "Table 4: Evidence for folding Arabic letter variants, counted over the NUST-UHWR transcriptions."));
add(C.table(ctx,
  ["Arabic form", "Count", "Urdu form", "Count", "Arabic share"],
  [
    ["U+064A ي", "26", "U+06CC ی", "43,659", "0.06%"],
    ["U+0647 ه", "14", "U+06C1 ہ", "23,699", "0.06%"],
    ["U+0629 ة", "22", "U+06C1 ہ", "23,699", "0.09%"],
    ["U+0623 أ", "2", "U+0627 ا", "53,874", "0.004%"],
    ["U+0643 ك", "0", "U+06A9 ک", "29,743", "absent; mapped because a VLM may emit it"],
  ],
  [1700, 1100, 1700, 1300, 3226], { center: [1, 3] }));
add(C.spacer());
add(C.para(ctx,
  "The CTC vocabulary is built from the training split only, with the blank at index 0: 110 outputs for the handwritten corpus and 152 for the printed one. It was measured, not assumed, that no character occurs only in validation or test, so there is no vocabulary-induced error floor for the CRNN, a floor that would not have applied to the VLM."));

add(C.h2("3.2 Algorithm"));
add(C.h3("3.2.1 Architecture"));
add(C.para(ctx,
  "The recognizer is a CRNN {shi2017} implemented from scratch in PyTorch {pytorch2019}; nothing is pre-trained or downloaded. Table 5 lists the layers for a 64-pixel-high input of width W. The CNN reduces the height to 1 while reducing the width by exactly 4, so a line image becomes a sequence of T = ⌊⌊W/2⌋/2⌋ feature vectors of dimension 512. A two-layer bidirectional LSTM with 256 units per direction reads the sequence in both directions, which matters for a joined script where a letter’s shape depends on both neighbours, and a linear layer maps each frame to log-probabilities over the vocabulary plus blank."));
add(C.caption(ctx, "Table 5: CRNN layers for a 1 × 64 × W grayscale input. GN = GroupNorm with 32 groups."));
add(C.table(ctx,
  ["Stage", "Layers", "Output (channels × height × width)"],
  [
    ["CNN block 1", "conv 3×3, 64 + GN + ReLU; max-pool 2×2", "64 × 32 × W/2"],
    ["CNN block 2", "conv 3×3, 128 + GN + ReLU; max-pool 2×2", "128 × 16 × W/4"],
    ["CNN block 3", "2 × (conv 3×3, 256 + GN + ReLU); max-pool (2,1)", "256 × 8 × W/4"],
    ["CNN block 4", "2 × (conv 3×3, 512 + GN + ReLU); max-pool (2,1)", "512 × 4 × W/4"],
    ["Height collapse", "conv 4×1 (valid), 512 + GN + ReLU", "512 × 1 × T, T = W/4"],
    ["Sequence model", "BiLSTM, 2 layers, 256 units per direction, dropout 0.1", "T × 512"],
    ["Output", "linear 512 → n_classes; log-softmax; CTC loss", "T × 110 (handwritten) or T × 152 (printed)"],
    ["Parameters", "", "8,763,630 (handwritten); 8,785,176 (printed; wider output layer only)"],
  ],
  [1700, 4000, 3326]));
add(C.spacer());
add(C.para(ctx,
  "Two design choices depart from the original CRNN and were forced by evidence. **GroupNorm instead of BatchNorm** {wu2018groupnorm} after every convolution: images range from 200 to 2,170 pixels wide and batches are width-bucketed, so consecutive batches have very different statistics and BatchNorm’s running averages matched no real batch. Measured on an untrained model, training-mode and evaluation-mode outputs differed by 0.143 with BatchNorm and by exactly 0 with GroupNorm. **Width downsampling of 4, not 8**: CTC needs at least as many frames as characters, plus one per pair of repeated characters. Checked over all 10,604 handwritten lines, W/4 leaves a smallest margin of 27 frames with no violation, whereas W/8 would violate the constraint for 59 lines and make their loss infinite."));
add(C.h3("3.2.2 Reading direction and CTC"));
add(C.para(ctx,
  "Urdu is written right to left, so the first character of a transcription sits at the right-hand end of the image, while the CNN produces frames from left to right. CTC alignments are monotonic: character i must align at or after character i−1 {graves2006}. With an unflipped image the required alignment runs backwards and CTC cannot express it; a BiLSTM can in principle buffer the whole line and emit it reversed, but in practice the model only ever learned the marginal character distribution. The fix is to **mirror every image left-to-right inside the data loader**, for training, evaluation and the demo alike. The stored Unicode string is never reversed; only the pixels are. Section 4.2 gives the controlled evidence for this choice, which was the decisive step of the project."));
add(C.h3("3.2.3 Training procedure"));
add(C.para(ctx,
  "Both domains use the same settings (Table 6); only the data, and what the data forces (resizing, pixel statistics, padding value, vocabulary size), differ. Inputs are standardized with the training split’s measured pixel mean and standard deviation; padding is expressed in the standardized space so that padded columns look like paper, not like a large constant signal. Batches are width-bucketed so that each batch contains lines of similar width, which cut padding from 33.7% to about 0.2% of each batch tensor on the handwritten data and from 45.2% to 0.3% on the printed data. CTC input lengths come from each sample’s true width, never the padded width, and the CTC loss is computed in float32 even under mixed precision, because it sums many log-probabilities and is unstable in half precision. The best checkpoint is selected on validation CER alone; the training script never opens the test manifest."));
add(C.caption(ctx, "Table 6: Training settings, identical for both domains."));
add(C.table(ctx,
  ["Setting", "Value", "Setting", "Value"],
  [
    ["Optimizer", "AdamW {loshchilov2019}", "Learning rate", "1e-3 (3e-4 plateaued, Section 4.2)"],
    ["Weight decay", "0.01", "Gradient clipping", "5.0"],
    ["Batch size", "16, width-bucketed", "Epochs", "30"],
    ["Mixed precision", "on (GPU); CTC loss in float32", "Seed", "42"],
    ["Input", "1 × 64 × W, standardized, mirrored", "Decoding", "greedy CTC, no language model"],
    ["Checkpoint selection", "best validation CER", "Hardware", "Google Colab, Tesla T4 (15 GB)"],
  ],
  [1900, 2613, 1900, 2613]));
add(C.spacer());
add(C.h3("3.2.4 Evaluation protocol"));
add(C.para(ctx,
  "Every number comes from one shared module that both models will use. CER and WER are **corpus-aggregated**: substitutions, deletions and insertions are summed over the whole split and divided by the total reference length, rather than averaging per-line rates, which would let very short lines dominate. Spaces count as characters. The three error types are reported alongside the rate. Each run reports the normalized score (primary) and the raw score (secondary). One minus CER is never called accuracy, because CER can exceed one on short references. Also reported are the parameter count, inference latency at batch size one with the device stated, peak GPU memory and training time. Latency and memory are only comparable across models when measured on the same device class. The test split is evaluated once, after model selection is final. The metric code is covered by 67 automated tests, including a fairness case in which a model that spells out the U+FDFA ligature scores CER 0.0 against the single-code-point reference."));

add(C.h2("3.3 Implementation"));
add(C.para(ctx,
  "The code is a small Python 3.12 project with PyTorch {pytorch2019}; the local machine runs a CPU-only build for development and all training runs in Google Colab notebooks on a Tesla T4. Package versions are pinned because an unpinned install pulled in library versions whose APIs differ from published tutorials. Table 7 lists the components."));
add(C.caption(ctx, "Table 7: Repository components."));
add(C.table(ctx,
  ["Component", "Purpose"],
  [
    ["src/data/prepare_dataset.py", "parses each corpus, applies the declared exclusions, carves the by-book validation split, writes CSV manifests with raw and normalized text"],
    ["src/data/vocabulary.py", "CTC vocabulary from the training split, blank at index 0"],
    ["src/evaluation/normalize_text.py, metrics.py", "the single normalizer and the corpus-level CER/WER with S/D/I counts, shared by both models; 67 tests in scripts/test_evaluation.py"],
    ["src/crnn/model.py, dataset.py, decode.py", "the CRNN, the manifest-backed dataset with resizing, standardization, mirroring, width bucketing and per-sample CTC length checks, and greedy decoding"],
    ["src/crnn/train.py, evaluate.py", "training with validation each epoch and checkpointing; held-out evaluation with latency and per-sample CER. evaluate.py takes the vocabulary from the checkpoint and the loader settings from the same function train.py uses, so training and evaluation cannot silently diverge"],
    ["configs/crnn_handwritten.yaml, crnn_printed.yaml", "every result-affecting setting; a copy is stored inside each checkpoint"],
    ["scripts/overfit_test.py, audit_nust_uhwr.py, predict_image.py", "pipeline sanity check on 8 samples; dataset audit; single-image demo (not part of evaluation)"],
    ["notebooks/01_colab_crnn_training.ipynb, 02_colab_crnn_printed.ipynb", "Colab runners; checkpoints are written to Google Drive every epoch, after a session death cost an earlier run"],
    ["reports/dataset_card.md, experiment_log.md", "every dataset fact with its source, and an append-only, dated record of every run and decision"],
  ],
  [3200, 5826], { size: 18 }));
add(C.spacer());
add(C.para(ctx,
  "**Pipeline.** Download and verify checksums; audit; build manifests and vocabulary; run the overfit test; train on Colab with checkpoints on Drive; evaluate once on test; record everything in the experiment log. **Fairness rules enforced in code:** the training script never reads the test manifest; the evaluator takes its vocabulary from the checkpoint, not from the current manifests; preprocessing is defined once and imported by both training and evaluation; exclusions are declared in code with their measured reasons rather than applied by hand. **Checkpointing** goes straight to the mounted Drive path every epoch, after a 30-epoch run was lost when a Colab session died before its end-of-run copy."));

// ===== 4. Experiments and Results =====
add(C.h1("4. Experiments and Results"));
add(C.h2("4.1 Sanity checks"));
add(C.para(ctx,
  "Before any real run, an **overfit test** trains the full pipeline on 8 samples for 300 steps and must reach CER 0.0000 with all 8 lines exactly right. It passed for both domains (handwritten: 384 s on CPU; printed: loss 33.48 → 0.0044). It also caught a real bug: the word-level metric transform originally dropped empty predictions from the list, breaking reference/hypothesis alignment the moment an untrained model predicted an empty string; four regression tests now guard this. Two-epoch CPU smoke runs on 300 training lines confirmed the machinery end to end; their validation CER of 1.0000 is the expected all-blank stage of CTC learning, not a failure. None of these diagnostic checkpoints is a reportable result."));
add(C.h2("4.2 Diagnosing the training plateau (handwritten)"));
add(C.para(ctx,
  "The first full GPU run on the handwritten data (30 epochs, T4, batch 16, learning rate 3e-4, mixed precision, random batching) stalled: training loss sat at 2.89 at epoch 3 and 2.84 at epoch 30, with best validation CER 0.7258. Training and validation losses were equal, so it was not overfitting. Three hypotheses were tested in turn (Table 8). Each uncovered a real defect that was fixed and kept, but none moved the plateau. The actual cause was the reading direction (Section 3.2.2)."));
add(C.caption(ctx, "Table 8: Hypotheses tested for the plateau."));
add(C.table(ctx,
  ["Hypothesis", "Evidence", "Verdict"],
  [
    ["Width padding polluting BatchNorm", "33.7% of each batch tensor was padding with random batching", "real, fixed by width bucketing; a bucketed 5-epoch run matched the old run epoch for epoch, so not the cause"],
    ["Inputs never standardized", "measured mean 0.953, std 0.186; 93% of pixels near white", "real, fixed; plateau unchanged"],
    ["BatchNorm train/eval mismatch", "outputs differed by 0.143 between modes on an untrained model", "real, fixed with GroupNorm (now 0.0); plateau unchanged"],
    ["Learning rate", "3e-4 and 1e-3 both plateau at about 2.85–2.90", "not the cause"],
    ["**Reading direction vs. CTC monotonicity**", "controlled A/B below", "**the cause**"],
  ],
  [2600, 3000, 3426]));
add(C.spacer());
add(C.para(ctx,
  "The decisive experiment held everything fixed (1,000 training lines, 60 epochs, learning rate 1e-3, GroupNorm, width bucketing, same seed) and varied only whether images were mirrored (Table 9). The unflipped arm never left the plateau in 60 epochs; the flipped arm broke out at about epoch 36 and was still improving at epoch 60. An earlier 5-epoch comparison had pointed the other way, because at 5 epochs neither arm was reading yet; a diagnostic run must be long enough to reach the regime it claims to measure."));
add(C.caption(ctx, "Table 9: Controlled A/B on mirroring, 1,000 training lines, identical seed and budget."));
add(C.table(ctx,
  ["Epoch", "Train loss, no flip", "Train loss, flip", "Val CER, no flip", "Val CER, flip"],
  [
    ["30", "2.9229", "2.9042", "0.9717", "0.7653"],
    ["40", "2.9523", "2.4477", "0.8889", "0.6055"],
    ["50", "3.0377", "1.0320", "0.7214", "0.3420"],
    ["60", "2.9384", "**0.4412**", "0.6999", "**0.2677**"],
  ],
  [1226, 1950, 1950, 1950, 1950], { center: [0, 1, 2, 3, 4] }));
add(C.spacer());
add(C.h2("4.3 Final training runs"));
add(C.para(ctx,
  "With mirroring in place, each domain was trained once for 30 epochs with the settings in Table 6 (Table 10). Figure 2 shows the printed run epoch by epoch. The all-blank stage of CTC learning lasts two epochs (validation CER 1.0000); the model breaks out at epoch 3 and validation CER falls steeply to epoch 9 (0.1201). Validation loss reaches its minimum at epoch 14 (0.4522) while validation CER keeps edging down to its best at epoch 23 (0.0915); from epoch 24 validation loss climbs steadily to 0.6784 and validation CER worsens to 0.1097 at epoch 30 while training loss keeps falling to 0.0382. This is ordinary overfitting, so 30 epochs was enough and the epoch-23 checkpoint was selected on validation CER. Each epoch took a steady 59–61 s on the T4. On the handwritten data the best epoch was the last one (validation CER 0.1077), and validation was still improving when training stopped, so a longer run would likely do better; any such run must again be selected on validation only."));
add(pngFigure(path.join(__dirname, "fig_printed_training_curves.png"), 560));
add(C.caption(ctx, "Figure 2: The printed run (UTRSet-Real, Tesla T4). Left: CTC loss on the training and validation splits per epoch. Right: validation CER per epoch; the selected checkpoint is marked."));
add(C.spacer());
add(C.caption(ctx, "Table 10: The two final training runs."));
add(C.table(ctx,
  ["", "Printed (UTRSet-Real)", "Handwritten (NUST-UHWR)"],
  [
    ["Hardware", "Tesla T4, 15.6 GB", "Tesla T4"],
    ["Epochs", "30", "30"],
    ["Best epoch (validation CER)", "23 (0.0915)", "30 (0.1077)"],
    ["Validation CER at epoch 30", "0.1097", "0.1077"],
    ["Training time", "1,785.6 s (29.8 min)", "not recorded"],
    ["Peak GPU memory (training)", "2,827 MB", "not captured"],
    ["Padding after bucketing", "0.3% (from 45.2%)", "about 0.2% (from 33.7%)"],
    ["Checkpoint", "crnn_printed_best.pt", "crnn_handwritten_best.pt"],
  ],
  [2626, 3200, 3200]));
add(C.spacer());
add(C.h2("4.4 Test results"));
add(C.para(ctx,
  "Each best checkpoint was evaluated exactly once on its official test split (Table 11). Normalized and raw scores agree to four decimal places in both domains, which shows that the normalization choices are not carrying the result. Validation and test CER agree closely in both domains (0.0915 vs 0.1002 printed; 0.1077 vs 0.1068 handwritten), so model selection did not overfit the validation split."));
add(C.caption(ctx, "Table 11: Held-out test results. Greedy CTC decoding, no language model. Normalized score shown; raw score identical to four decimals."));
add(C.table(ctx,
  ["Metric", "Printed (UTRSet-Real)", "Handwritten (NUST-UHWR)"],
  [
    ["Test lines", "2,096", "1,061"],
    ["**CER**", "**0.1002**", "**0.1068**"],
    ["**WER**", "**0.3908**", "**0.3829**"],
    ["Character S / D / I", "3,671 / 3,868 / 2,360", "2,642 / 2,076 / 1,233"],
    ["Reference characters", "98,835", "55,730"],
    ["Word S / D / I", "6,223 / 1,031 / 1,066", "3,651 / 545 / 473"],
    ["Reference words", "21,288", "12,195"],
    ["Lines matched exactly", "215 (10.3%)", "44 (4.1%)"],
    ["Parameters", "8,785,176", "8,763,630"],
    ["Latency, batch size 1", "12.7 ms per image, Tesla T4", "371.2 ms per image, CPU (GPU re-measurement pending)"],
    ["Throughput, batch 16", "127.8 images/s, T4", "not measured"],
    ["Peak GPU memory", "2,827 MB", "not captured"],
  ],
  [2626, 3200, 3200]));
add(C.spacer());
add(C.h2("4.5 Error analysis"));
add(C.para(ctx,
  "**Printed.** Deletions slightly exceed substitutions (3,868 against 3,671), so the model more often drops a character than misreads one. The five worst lines by CER are all one- or two-word fragments such as page numbers, headers and captions, for example a single ۸ read as ۱۹ and a single 1 read as ۴2. CER is a ratio, so a one-character reference scores 2.0 against a two-character prediction; this is a property of the metric on short references, and the corpus-aggregated CER already weights such lines correctly."));
add(C.para(ctx,
  "**Handwritten.** Substitutions dominate (2,642), followed by deletions and insertions, and the typical failure is the expected one: broadly the right word shapes and rhythm with character-level mistakes. Two of the five worst test lines are different (Table 12): the model produced fluent, coherent Urdu that is entirely unrelated to the reference. A CTC model with no language model cannot invent coherent sentences; to produce that text it must be reading something. The likely explanation is that these two records are mislabelled, the same defect already confirmed for 04745.jpg. They are in the test split, so they are reported here and will be checked by inspection; they are not removed, because removing samples after seeing the score is not permitted."));
add(C.caption(ctx, "Table 12: Two handwritten test lines whose predictions are fluent Urdu unrelated to the reference (likely label defects)."));
add(urduPairTable(["Image", "Reference transcription", "Model prediction"], [
  ["02786.jpg", "منصوبہ کی تکمیل کی جانب نہیں بڑھ سکا۔ ایران نے اپنے", "اوراب بھی محبت اور دوستی کا پیغام دیا انبوں نے کہا کر ہم"],
  ["02792.jpg", "کے مطابق پاکستان کا مرکزی بینک سابقہ دور حکومت کے مقابلے میں", "شرکت کی جا سکے۔ خیر پورایو رورپورٹ) چونڈ کے قرب تریلر کی"],
], [1226, 3900, 3900]));
add(C.spacer());
add(C.para(ctx,
  "**Label noise floor.** The NUST-UHWR record itself documents spelling variation, punctuation inconsistency and unclear characters in its ground truth, and a later study reports label noise on it {riaz2022}. Neither model can reach zero error on this corpus, so a gap of a fraction of a percent between two models will not be meaningful."));
add(C.h2("4.6 Out-of-domain check"));
add(C.para(ctx,
  "To understand what the reported figure does and does not mean, the handwritten model was shown a phone photograph of a ruled notebook page, cropped to a line. On the raw photo it produced noise; after contrast clean-up (auto-contrast, or Otsu thresholding on ruled paper) it produced recognizably the right words with heavy character errors. The same preprocessing applied to 40 in-domain test lines changed CER only within noise, so the default pipeline was left unchanged. The reported CER is therefore an in-domain figure for clean, pre-segmented scans of this corpus; it does not transfer to arbitrary photographs, and the same caveat will apply to the VLM."));

// ===== 5. Comparison =====
add(C.h1("5. Comparison"));
add(C.h2("5.1 The two CRNN baselines side by side"));
add(C.para(ctx,
  "Table 13 places the two completed runs next to each other. **This is a summary, not a comparison.** The two corpora differ in writers, noise, test-set size and typography; that the two CERs land within 0.7 points of each other is a coincidence of two datasets, not a finding. The research question compares CRNN against VLM within each row, never printed against handwritten. What the table does show is that one architecture, one set of hyperparameters and one training recipe reach about 10% CER and 38–39% WER on both domains without any language model, that the printed model is the one that overfits within 30 epochs, and that the printed model is fast enough for interactive use on a T4."));
add(C.caption(ctx, "Table 13: Both CRNN baselines. Different corpora; not comparable with each other."));
add(C.table(ctx,
  ["", "Printed (UTRSet-Real)", "Handwritten (NUST-UHWR)"],
  [
    ["Test CER / WER", "0.1002 / 0.3908", "0.1068 / 0.3829"],
    ["Test lines", "2,096", "1,061"],
    ["Best validation CER (epoch)", "0.0915 (23)", "0.1077 (30)"],
    ["Still improving at epoch 30?", "no (overfitting from epoch 23)", "yes"],
    ["Dominant error type", "deletions", "substitutions"],
    ["Parameters", "8,785,176", "8,763,630"],
    ["Latency, batch 1", "12.7 ms (T4)", "371.2 ms (CPU)"],
    ["Training time", "29.8 min (T4)", "not recorded"],
  ],
  [2626, 3200, 3200]));
add(C.spacer());
add(C.h2("5.2 Against published results on the same corpora"));
add(C.para(ctx,
  "On NUST-UHWR, the dataset’s own paper reports a minimum CER of 5.28% with a CNN–RNN that uses n-gram language modelling at decoding time {zia2022}, and a recent transformer system with a pre-trained language-model refiner reports a character recognition rate of 96.24% {dey2025}. Neither figure is comparable with the 10.68% CER here: both use a language model, which this project deliberately excludes from the CRNN so that the planned comparison measures reading rather than language modelling; the second uses a different metric; and neither states the normalization used. On UTRSet-Real, the UTRNet paper {rahman2023} reports results for a higher-resolution, purpose-designed architecture; placing its number beside this project’s would require re-scoring its outputs under the shared protocol, which has not been done. The honest statement is that the baselines here are competent but not state-of-the-art specialist systems, which is what a baseline for a controlled comparison should be: the same recipe for both domains, with no decoding aids that the other side does not get."));
add(C.h2("5.3 The planned comparison with the VLM"));
add(C.para(ctx,
  "The next phase fills the remaining rows of the comparison (Table 14). The candidate named in the project brief, Qwen2.5-VL-3B-Instruct {bai2025}, is to be verified before any code is written: licence, whether it produces sensible Urdu Nastaliq zero-shot on real NUST-UHWR lines, the supported library version, honestly measured memory for inference and for LoRA fine-tuning at the project’s image resolution, and whether a smaller model is the realistic choice. The VLM will read the same manifests, be scored by the same metrics module, use one fixed OCR prompt recorded verbatim with all generation settings, and have its output cleaned by one documented rule applied to every sample. Zero-shot and fine-tuned results will be reported as separate rows, prompt choices will be made on validation data only, and latency and memory will be measured on the same T4 class as the CRNN. One capability difference will be discussed but kept out of the tables: a VLM can read a whole page without a line-segmentation stage, whereas the CRNN reads one pre-segmented line; mixing segmentation into the comparison would confound reading errors with segmentation errors."));
add(C.caption(ctx, "Table 14: The comparison table the project will complete. Rows marked pending await the VLM phase."));
add(C.table(ctx,
  ["Domain", "Model", "CER", "WER", "Params", "Latency (T4)", "Peak GPU mem"],
  [
    ["Printed", "CRNN + CTC", "0.1002", "0.3908", "8.79 M", "12.7 ms", "2,827 MB"],
    ["Printed", "VLM zero-shot", "pending", "pending", "pending", "pending", "pending"],
    ["Printed", "VLM + LoRA", "pending", "pending", "pending", "pending", "pending"],
    ["Handwritten", "CRNN + CTC", "0.1068", "0.3829", "8.76 M", "pending (371.2 ms on CPU)", "pending"],
    ["Handwritten", "VLM zero-shot", "pending", "pending", "pending", "pending", "pending"],
    ["Handwritten", "VLM + LoRA", "pending", "pending", "pending", "pending", "pending"],
  ],
  [1300, 1500, 900, 900, 1000, 1926, 1500], { size: 18, center: [2, 3, 4, 5, 6] }));
add(C.spacer());

// ===== 6. Conclusion =====
add(C.h1("6. Conclusion"));
add(C.para(ctx,
  "The first half of the project is complete. Two public Urdu line corpora, one printed and one handwritten, were verified from their official sources, audited on disk, and prepared with documented exclusions and a by-book validation split where none was shipped. A shared evaluation protocol was built and tested: NFKC-based normalization with evidence-backed folding of Arabic letter variants, corpus-level CER and WER with error-type counts, and rules that keep both sides of the comparison equal. A CRNN+CTC recognizer was implemented from scratch and trained with one recipe on both domains, reaching test CER 0.1002 / WER 0.3908 on 2,096 printed lines and CER 0.1068 / WER 0.3829 on 1,061 handwritten lines, with greedy decoding and no language model."));
add(C.para(ctx,
  "In terms of the research questions in Section 1.4, the completed work supplies the CRNN side of RQ1, RQ2 and RQ4, and the error profiles that RQ5 will compare against. RQ3 and the comparisons themselves cannot be answered until the VLM rows exist; no result so far favours either model family."));
add(C.para(ctx,
  "The work also produced findings that do not appear in the headline numbers. The most important is that a right-to-left script must be mirrored before a left-to-right CNN with CTC can learn it; every earlier run had stalled near CER 0.75 regardless of learning rate, normalization, batching or precision, and a controlled A/B isolated the cause. GroupNorm, width bucketing and input standardization were each real defects fixed along the way. The audits found undocumented label defects in both corpora, and the error analysis points to two more in the handwritten test split, which will be inspected and reported rather than removed."));
add(C.para(ctx,
  "**Limitations.** The reported figures are in-domain: the model does not read phone photographs of notebook pages. The corpora carry documented label noise, so small differences between models will not be meaningful. The handwritten run stopped while still improving, and its latency was measured on CPU; its peak memory was not captured. The comparison that is the project’s purpose cannot be drawn until the VLM rows exist."));
add(C.para(ctx,
  "**Next steps.** (1) Re-run the frozen handwritten checkpoint on a T4 to obtain comparable latency and memory; its CER must come back as exactly 0.1068, since decoding is deterministic. (2) Inspect test images 02786.jpg and 02792.jpg and record the outcome in the dataset card. (3) Verify the VLM candidate against the six questions above; measure zero-shot behaviour on validation; fine-tune with LoRA on the same splits with adapters saved to Drive every epoch; evaluate on test once. (4) Complete Table 14 within each domain, with the error profiles and the threats to validity set out here."));

add(C.referenceList(ctx));

C.save(C.buildDocument({ headerText: "Semester Project Report — Urdu Text Recognition", children }), out);
