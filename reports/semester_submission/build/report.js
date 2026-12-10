// Builds the semester-project Report as a .docx, covering the work done so far
// (printed-only scope: CRNN baseline complete; VLM trained and validated,
// test pending). Structure follows the instructor's outline:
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

const TITLE = "Comparative Evaluation of CRNN and Fine-Tuned Vision-Language Models for Printed Urdu Text Recognition";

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
    "Progress report: shared evaluation protocol, CRNN baseline, and VLM validation results",
    "Master of Science in Machine Learning and Artificial Intelligence",
    "Pakistan Navy Engineering College (PNEC), National University of Sciences and Technology (NUST)",
    "Submitted by: Alqama Bin Shuja        Registration Id: 583270",
    "Supervisor: ____________________",
    "December 2026",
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
  "Real printed material brings difficulties of its own on top of the script: the corpus used in this project consists of scans of old books with grey paper, bleed-through, uneven lighting and many type sizes {rahman2023}. The transcriptions also carry some label noise, including thirty transcriptions that occur in both the training and the test split (mostly bare numerals), which means that no recognizer can reach zero error on this corpus and that very small differences between models are not meaningful. These facts shape the experimental design described in Section 1.6 and Section 3."));

add(C.h2("1.3 Problem Statement"));
add(C.para(ctx,
  "Given an image of a single line of printed Urdu text, the task is to produce its Unicode transcription in logical reading order. Two very different model families can perform this task. A CRNN with CTC is small, fast and purpose-built, but it learns only from the transcriptions it is shown. A pre-trained VLM brings broad visual and linguistic knowledge and can be adapted cheaply with PEFT, but it is far larger, slower, and its ability on Urdu Nastaliq is unproven."));
add(C.para(ctx,
  "Published results do not settle the question. Urdu recognition papers use different datasets, different text normalization, different metrics (character recognition rate in one paper, character error rate in another), and different decoding aids such as n-gram language models, so their numbers cannot be placed side by side {neudecker2021,baek2019}. The recent studies that do evaluate VLMs on Urdu use either closed commercial models or zero-shot prompting without fine-tuning {yaqoob2026,arif2025}, and none of them trains a CRNN on the same data for a direct comparison. **There is, to the author’s knowledge, no controlled, like-for-like comparison of a CRNN+CTC baseline and a parameter-efficiently fine-tuned open-weights VLM on printed Urdu text recognition, evaluated on identical examples with identical normalization and metric code.** This project fills that gap under the realistic constraint of free-tier GPU compute. (An earlier phase of the project also covered a handwritten domain; the scope was narrowed to printed text on 8 December 2026, as Section 1.6 records.)"));

add(C.h2("1.4 Research Questions"));
add(C.para(ctx, "The project is organized around the following questions. No winner is assumed in advance."));
add(C.numbered(ctx, [
  "**RQ1 (accuracy).** On real printed Urdu text lines (UTRSet-Real), how does a CRNN+CTC baseline trained from scratch compare with a small VLM fine-tuned with LoRA, in character error rate (CER) and word error rate (WER), when both are evaluated on the same test lines with the same normalization and the same metric code?",
  "**RQ2 (value of fine-tuning).** How much does parameter-efficient fine-tuning improve the VLM over its zero-shot behaviour, with the two results labelled and reported separately?",
  "**RQ3 (cost).** What are the practical trade-offs between the two approaches in parameter count, inference latency at batch size one, peak GPU memory and training time, measured on the same device class?",
  "**RQ4 (error behaviour).** How do the two model families differ in the kinds of errors they make, that is, in their substitution, deletion and insertion profiles, and in their sensitivity to Unicode normalization?",
]));

add(C.h2("1.5 Objectives"));
add(C.para(ctx, "To answer these questions the project has the following objectives:"));
add(C.numbered(ctx, [
  "Build one shared evaluation protocol: a single Unicode normalizer and a single corpus-level CER/WER implementation with substitution, deletion and insertion counts, covered by automated tests, and used to score every model in the study.",
  "Obtain, verify and audit a printed Urdu line-level dataset from its official source; record licence, counts, splits and every exclusion with its reason.",
  "Implement, train and evaluate a CRNN+CTC baseline with greedy decoding and no external language model.",
  "Verify the feasibility of a candidate small VLM on the available hardware; measure its zero-shot behaviour; fine-tune it with LoRA or QLoRA on exactly the same training and validation splits; evaluate on the test split once, after model selection is complete.",
  "Compare the models on accuracy and on cost, with latency and memory measured on the same device class for both.",
  "Document threats to validity, including label noise in the corpus, the in-domain nature of the reported figures, and the differences in capability (such as full-page reading) that the line-level protocol deliberately holds constant.",
]));

add(C.h2("1.6 Scope and Delimitations"));
add(C.para(ctx, "The study is deliberately narrow so that its comparison is controlled. The following boundaries apply."));
add(C.bullets(ctx, [
  "**Line-level recognition only.** Both models receive one pre-segmented text line and return its transcription. Page layout analysis and text-line segmentation are separate stages and are out of scope. A VLM can in principle read a whole page without a segmentation stage; that capability is discussed as a qualitative difference but is kept out of the quantitative comparison, because segmentation errors would otherwise be confused with reading errors.",
  "**One dataset, one domain: printed.** The study uses UTRSet-Real {rahman2023}, 11,161 real scanned book lines released under CC BY-NC-SA 4.0 for academic use. An earlier phase of the project also included a handwritten domain (NUST-UHWR, with its own completed CRNN baseline); **the scope was narrowed to printed text on 8 December 2026**, and the handwritten artifacts were removed from the study. Their records remain in the project's append-only experiment log, and no handwritten figure appears in this report's results.",
  "**Identical data on both sides.** Both models read the same manifest files, the same training, validation and test splits, and the same exclusions. No synthetic or additional data is given to one model and withheld from the other.",
  "**No external language model on one side.** The CRNN uses greedy CTC decoding without a language model because the VLM already contains one; adding a beam-search language model to the CRNN alone would measure language modelling, not reading.",
  "**Zero-shot and fine-tuned VLM results are reported as separate rows,** and prompt-only inference is never described as fine-tuning. Any prompt choice is made on validation data only.",
  "**Compute budget.** All training runs on a free-tier cloud Tesla T4 (about 15 GB, no bfloat16 support): Google Colab, with Kaggle Notebooks as the fallback when Colab's free quota is in cooldown - both serve the same T4 class, so latency and memory stay comparable. The local machine has a 2 GB Quadro M620 and is used only for CPU-side development. This budget rules out full fine-tuning of a VLM and dictates a small model, 4-bit quantization and LoRA adapters.",
  "**Not in scope.** Deployment, a user-facing application, other languages, speech, handwriting, and the recognition of full pages or photographs taken with a phone camera. The reported error rates are in-domain figures for this corpus and are not claimed to transfer to arbitrary documents.",
]));

add(C.h2("1.7 Significance of the Study"));
add(C.para(ctx,
  "**Practical significance.** Institutions in Pakistan that digitize Urdu material, such as libraries, archives, newspapers, courts and examination boards, face a concrete choice between a small specialist model they can train and run cheaply and a large general model that promises more but costs more. This study gives them evidence collected under equal conditions: how much accuracy each approach delivers on real printed lines, and what each costs in memory, time and hardware."));
add(C.para(ctx,
  "**Methodological significance.** The project contributes a reusable fair-comparison protocol for Urdu recognition: shared normalization, corpus-level CER and WER with error-type counts, documented exclusions, by-book validation splitting for the printed corpus, and a rule that both models are scored by the same code. It also documents pitfalls that are specific to right-to-left scripts and generative models, including the interaction between CTC’s monotonic alignment and a right-to-left image, and the fact that a generative model may emit a ligature as its component letters while the ground truth stores a single presentation-form code point, so that scoring without Unicode compatibility normalization {unicode_uax15} would penalize a correct reading."));
add(C.para(ctx,
  "**Contribution to the data community.** The dataset audits performed for this project record label conflicts and duplicate images that are not documented in the official releases. Reporting them, rather than silently removing them, helps future users of these corpora interpret their own results."));

add(C.h2("1.8 Overview of the Work and Structure of This Report"));
add(C.para(ctx,
  "The study is a controlled comparative experiment with two experiment groups (Table 2). The two models are varied; the data, splits, normalization and metric code are held constant. Model selection uses the validation split only, and the test split is evaluated once per model, after selection is final. **This report covers what has been completed:** the dataset and its audit, the shared evaluation protocol, the CRNN baseline (trained and evaluated once on the official test split), and the VLM phase up to and including its validation scores - the zero-shot baseline, a QLoRA fine-tune, and the fine-tuned validation score. The VLM's single test evaluation per label is deliberately still pending, so that nothing can be tuned after seeing it. All training and evaluation ran on a free-tier cloud Tesla T4; the local machine has a 2 GB GPU and was used for development on CPU only."));
add(C.caption(ctx, "Table 2: The two experiment groups and their status."));
add(C.table(ctx,
  ["Group", "Model", "Dataset", "Status"],
  [
    ["1", "CRNN + CTC", "UTRSet-Real", "Complete: test CER 0.1002, WER 0.3908"],
    ["2a", "VLM, zero-shot", "UTRSet-Real", "Validation scored: CER 0.6251, WER 0.9673; test pending"],
    ["2b", "VLM, QLoRA fine-tuned", "UTRSet-Real", "Trained; validation scored: CER 0.2790, WER 0.6253; test pending"],
  ],
  [800, 2900, 1700, 3626], { center: [0] }));
add(C.spacer());
add(C.para(ctx,
  "**Main results so far.** On the 2,096-line printed test split the CRNN reaches a character error rate (CER) of 0.1002 and a word error rate (WER) of 0.3908, with greedy CTC decoding and no language model, by design, because the VLM it is compared with contains a language model already. On the 986-line validation split, the VLM (Qwen2.5-VL-3B-Instruct {bai2025}, 4-bit) reads at CER 0.6251 zero-shot; after a one-epoch QLoRA fine-tune of 29.9 million adapter parameters its validation CER halves to 0.2790. The CRNN's validation CER on the same split is 0.0915, so the specialist baseline currently leads by a wide margin on accuracy and by roughly five hundred times on latency; the final test-split comparison is still to be run, once, per label. An earlier methodological finding carries the whole project: because Urdu runs right to left and CTC aligns monotonically, the line image must be mirrored before a left-to-right CNN reads it; without this the model never learned to read at all."));
add(C.para(ctx,
  "**Structure of this report.** Section 2 gives the background needed to follow the method; a separate literature review document surveys the prior work in detail. Section 3 describes the data and their source, the recognition algorithms, and the implementation. Section 4 reports the experiments: the sanity checks, the reading-direction finding, the CRNN training and test results with error analysis, and the VLM phase with its validation results. Section 5 places the models side by side on the validation split, relates the baseline to published results on the same corpus, and sets out the final test comparison. Section 6 concludes with the limitations and the next steps."));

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
  "The corpus was selected after its official pages were verified. **UTRSet-Real** {rahman2023,utrnet_repo} contains 11,161 text lines cropped from real scans of Urdu books, released by the UTRNet project under the CC BY-NC-SA 4.0 licence for academic, non-commercial use, which requires citing the paper and passing the licence on to derivatives, including trained weights (a constraint that also applies to the LoRA adapter trained in this project). The archive (211,701,799 bytes) was checksum-verified (MD5 38992ee7031c39bd61755ffc60aaf992) and is re-verified on every cloud session before use. Figure 1 shows one training line."));
add(figure(path.join(REPO, "data/raw/utrset_real/UTRSet-Real/train/test/010_005_22.jpg"), 560));
add(urduPara("کے ترقی پسند صاحبان عقل و فہم اس تسلی بخش خیال کے عادی"));
add(C.caption(ctx, "Figure 1: One training line from UTRSet-Real with its transcription (1305 × 61 px, image 010_005_22)."));
add(C.spacer());
add(C.h3("3.1.2 Audits, splits and exclusions"));
add(C.para(ctx,
  "The archive was audited on disk against the figures stated on its official page, and every discrepancy was recorded rather than silently resolved. Table 3 summarizes the resulting splits. The counts below are the ones used in every experiment, by both models."));
add(C.caption(ctx, "Table 3: UTRSet-Real as used, after audit. The test split is the official one, untouched."));
add(C.table(ctx,
  ["", "UTRSet-Real (printed)"],
  [
    ["Images in archive", "11,161"],
    ["Image height", "natural scan size, 322 distinct heights; resized to 64 px"],
    ["Width range (px)", "34 – 2,356"],
    ["Official splits", "train 9,065 / test 2,096; no validation split"],
    ["Validation split", "carved from train by book: 12 of 108 books, seed 42, 986 lines"],
    ["Exclusions", "10 train records too narrow at height 64 to give CTC enough frames; 5 of them are block or page crops, not lines"],
    ["**Used: train / val / test**", "**8,069 / 986 / 2,096 = 11,151**"],
    ["Characters (train) / CTC outputs", "151 / 152"],
    ["Characters only in val or test", "0"],
    ["Pixel mean / std (train)", "0.570364 / 0.195030 (grey book paper)"],
    ["Padding value", "0.714 (modal pixel)"],
    ["Identical transcriptions across splits", "30 train/test, mostly bare numerals; reported, not removed"],
  ],
  [3426, 5600]));
add(C.spacer());
add(C.para(ctx,
  "Two audit findings deserve comment. First, the ground-truth files are not reliably tab-separated: 18 training lines use a space and 12 labels contain a stray tab, so a naive tab split silently mis-parses 30 records; the loader instead takes the file name as the first whitespace-delimited token and reads all 11,161 records. Second, the validation split is carved by book, never by line, because lines from one page share a scan and a typeface and a line-level split would make validation optimistic; the authors themselves split train from test by book, with no book in both. The test split is untouched, so every reported test figure is over the full official split."));
add(C.h3("3.1.3 Text normalization and vocabulary"));
add(C.para(ctx,
  "Both models are scored on normalized text, with the raw score reported alongside as a stricter secondary figure. The normalizer applies Unicode NFKC {unicode_uax15}, which expands Arabic Presentation Forms (single code points for whole ligatures) into their letters, and then folds Arabic letter variants to their Urdu forms. The decision is backed by measurement on this corpus: counted over the raw labels of all 11,151 used records (8 December 2026), NFKC alone changes 101 labels, no presentation-form ligature occurs in the ground truth, and the Arabic letter variants of Table 4 appear about 1,260 times - the signature of annotator keyboard inconsistency, since the Arabic and Urdu code points are visually identical on the page. A generative VLM will often emit the Urdu-preferred code point where the ground truth stores the Arabic one; without the shared folding it would be penalized for output a human cannot distinguish from correct, while the CRNN, which predicts only vocabulary indices learned from these same labels, cannot make that error class. Shared normalization is therefore a fairness requirement, not a cosmetic choice. Diacritics are kept, and digits are not folded, because ASCII and Arabic-Indic digits look different on the page and reading one as the other is a genuine error. Genuine Urdu letters (آ ؤ ئ ھ ے) are never folded; ؤ for example appears 228 times and is simply part of the language."));
add(C.caption(ctx, "Table 4: Arabic letter variants folded by the normalizer, counted over the raw UTRSet-Real labels (11,151 records, measured 2026-12-08)."));
add(C.table(ctx,
  ["Arabic form", "Count", "Folded to"],
  [
    ["U+0647 ه (heh)", "498", "U+06C1 ہ"],
    ["U+064A ي (yeh)", "318", "U+06CC ی"],
    ["U+0629 ة (teh marbuta)", "117", "U+06C1 ہ"],
    ["U+0623 أ (alef with hamza)", "99", "U+0627 ا"],
    ["U+0643 ك (kaf)", "absent in labels", "U+06A9 ک (mapped because a VLM may emit it)"],
  ],
  [2600, 1800, 4626], { center: [1] }));
add(C.spacer());
add(C.para(ctx,
  "The CTC vocabulary is built from the training split only, with the blank at index 0: 152 outputs. It was measured, not assumed, that no character occurs only in validation or test, so there is no vocabulary-induced error floor for the CRNN, a floor that would not have applied to the VLM."));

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
    ["Output", "linear 512 → n_classes; log-softmax; CTC loss", "T × 152"],
    ["Parameters", "", "8,785,176"],
  ],
  [1700, 4000, 3326]));
add(C.spacer());
add(C.para(ctx,
  "Two design choices depart from the original CRNN and were forced by evidence. **GroupNorm instead of BatchNorm** {wu2018groupnorm} after every convolution: images range from 200 to 2,170 pixels wide and batches are width-bucketed, so consecutive batches have very different statistics and BatchNorm’s running averages matched no real batch. Measured on an untrained model, training-mode and evaluation-mode outputs differed by 0.143 with BatchNorm and by exactly 0 with GroupNorm. **Width downsampling of 4, not 8**: CTC needs at least as many frames as characters, plus one per pair of repeated characters. This constraint was checked exhaustively (first over the pilot corpus of the project's earlier phase, where W/8 would have made the loss infinite for 59 lines); for UTRSet-Real the same per-sample check is what produced the ten training exclusions, and after them no used line violates it."));
add(C.h3("3.2.2 Reading direction and CTC"));
add(C.para(ctx,
  "Urdu is written right to left, so the first character of a transcription sits at the right-hand end of the image, while the CNN produces frames from left to right. CTC alignments are monotonic: character i must align at or after character i−1 {graves2006}. With an unflipped image the required alignment runs backwards and CTC cannot express it; a BiLSTM can in principle buffer the whole line and emit it reversed, but in practice the model only ever learned the marginal character distribution. The fix is to **mirror every image left-to-right inside the data loader**, for training, evaluation and the demo alike. The stored Unicode string is never reversed; only the pixels are. Section 4.2 gives the controlled evidence for this choice, which was the decisive step of the project."));
add(C.h3("3.2.3 Training procedure"));
add(C.para(ctx,
  "Table 6 lists the training settings. Inputs are standardized with the training split’s measured pixel mean and standard deviation; padding is expressed in the standardized space so that padded columns look like paper, not like a large constant signal. Batches are width-bucketed so that each batch contains lines of similar width, which cut padding from 45.2% to 0.3% of each batch tensor. CTC input lengths come from each sample’s true width, never the padded width, and the CTC loss is computed in float32 even under mixed precision, because it sums many log-probabilities and is unstable in half precision. The best checkpoint is selected on validation CER alone; the training script never opens the test manifest."));
add(C.caption(ctx, "Table 6: CRNN training settings."));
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
    ["src/vlm/data.py, generate.py, finetune.py, evaluate.py", "the VLM side: the same manifests and height-64 image convention; 4-bit loading, greedy generation and one documented output-cleaning rule; the QLoRA training loop (language-side LoRA only, vision tower frozen, test split never opened); evaluation through the SAME src/evaluation metrics, with --label zero_shot/fine_tuned enforced against the adapter so prompt-only inference can never be filed as fine-tuned"],
    ["configs/crnn_printed.yaml, vlm_printed.yaml", "every result-affecting setting; the CRNN config is stored inside its checkpoint, the VLM config inside the adapter's run record"],
    ["scripts/overfit_test.py, predict_image.py", "pipeline sanity check on 8 samples; single-image demo (not part of evaluation)"],
    ["notebooks/02_colab_crnn_printed.ipynb, 03_colab_vlm_printed.ipynb, 04_kaggle_vlm_printed.ipynb", "cloud runners (Colab, plus a Kaggle fallback for quota cooldowns); checkpoints and adapters are written to persistent storage during the run, after a session death cost an earlier run"],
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
  "Before any real run, an **overfit test** trains the full pipeline on 8 samples for 300 steps and must reach CER 0.0000 with all 8 lines exactly right. It passed (loss 33.48 → 0.0044). It also caught a real bug: the word-level metric transform originally dropped empty predictions from the list, breaking reference/hypothesis alignment the moment an untrained model predicted an empty string; four regression tests now guard this. Two-epoch CPU smoke runs on 300 training lines confirmed the machinery end to end; their validation CER of 1.0000 is the expected all-blank stage of CTC learning, not a failure. None of these diagnostic checkpoints is a reportable result."));
add(C.h2("4.2 The reading-direction finding"));
add(C.para(ctx,
  "The decisive methodological finding of the project predates its current scope: it was established during the earlier pilot phase, on the since-removed handwritten corpus, and carried over to the printed training unchanged. The first full GPU runs stalled at a training loss near 2.85–2.90 and a validation CER near 0.73 regardless of learning rate. Three plausible causes were tested in turn - width padding polluting BatchNorm (33.7% of each batch tensor was padding; fixed with width bucketing), unstandardized inputs (fixed), and BatchNorm's train/eval mismatch under width-bucketed batches (outputs differed by 0.143 between modes on an untrained model; fixed with GroupNorm, now exactly 0) - each a real defect that was fixed and kept, yet none moved the plateau. A controlled A/B that held everything fixed (1,000 training lines, 60 epochs, same seed) and varied only whether images were mirrored isolated the true cause: the unflipped arm never left the plateau in 60 epochs, while the flipped arm broke out and reached a validation CER of 0.2677 by epoch 60 against 0.6999 unflipped. The explanation is the one given in Section 3.2.2: CTC's monotonic alignment cannot express a right-to-left reading of left-to-right frames. The full diagnosis, with its tables, is preserved in the project's append-only experiment log; one lesson worth repeating is that an earlier 5-epoch comparison had pointed the other way, because at 5 epochs neither arm was reading yet - a diagnostic run must be long enough to reach the regime it claims to measure."));
add(C.h2("4.3 The final CRNN training run"));
add(C.para(ctx,
  "With mirroring in place, the model was trained once for 30 epochs with the settings in Table 6. Figure 2 shows the run epoch by epoch. The all-blank stage of CTC learning lasts two epochs (validation CER 1.0000); the model breaks out at epoch 3 and validation CER falls steeply to epoch 9 (0.1201). Validation loss reaches its minimum at epoch 14 (0.4522) while validation CER keeps edging down to its best at epoch 23 (0.0915); from epoch 24 validation loss climbs steadily to 0.6784 and validation CER worsens to 0.1097 at epoch 30 while training loss keeps falling to 0.0382. This is ordinary overfitting, so 30 epochs was enough and the epoch-23 checkpoint was selected on validation CER. Each epoch took a steady 59–61 s on the T4; the whole run took 29.8 minutes with a peak GPU memory of 2,827 MB."));
add(pngFigure(path.join(__dirname, "fig_printed_training_curves.png"), 560));
add(C.caption(ctx, "Figure 2: The CRNN training run (UTRSet-Real, Tesla T4). Left: CTC loss on the training and validation splits per epoch. Right: validation CER per epoch; the selected checkpoint is marked."));
add(C.spacer());
add(C.h2("4.4 CRNN test result"));
add(C.para(ctx,
  "The best checkpoint was evaluated exactly once on the official test split (Table 8). Normalized and raw scores agree to four decimal places, which shows that the normalization choices are not carrying the result. Validation and test CER agree closely (0.0915 vs 0.1002), so model selection did not overfit the validation split."));
add(C.caption(ctx, "Table 8: CRNN held-out test result. Greedy CTC decoding, no language model. Normalized score shown; raw score identical to four decimals."));
add(C.table(ctx,
  ["Metric", "Printed (UTRSet-Real)"],
  [
    ["Test lines", "2,096"],
    ["**CER**", "**0.1002**"],
    ["**WER**", "**0.3908**"],
    ["Character S / D / I", "3,671 / 3,868 / 2,360"],
    ["Reference characters", "98,835"],
    ["Word S / D / I", "6,223 / 1,031 / 1,066"],
    ["Reference words", "21,288"],
    ["Lines matched exactly", "215 (10.3%)"],
    ["Parameters", "8,785,176"],
    ["Latency, batch size 1", "12.7 ms per image, Tesla T4"],
    ["Throughput, batch 16", "127.8 images/s, T4"],
    ["Peak GPU memory (training)", "2,827 MB"],
  ],
  [3426, 5600]));
add(C.spacer());
add(C.h2("4.5 CRNN error analysis"));
add(C.para(ctx,
  "Deletions slightly exceed substitutions (3,868 against 3,671), so the model more often drops a character than misreads one. The five worst lines by CER are all one- or two-word fragments such as page numbers, headers and captions, for example a single ۸ read as ۱۹ and a single 1 read as ۴2. CER is a ratio, so a one-character reference scores 2.0 against a two-character prediction; this is a property of the metric on short references, and the corpus-aggregated CER already weights such lines correctly."));
add(C.para(ctx,
  "**Label noise floor.** The corpus consists of real scans of old books with degradation and bleed-through, and thirty transcriptions occur in both the training and the test split (mostly bare numerals; reported, not removed). No recognizer reaches zero error on such a corpus, so a gap of a fraction of a percent between two models will not be meaningful. The reported CER is an in-domain figure for clean, pre-segmented scans of this corpus; it does not transfer to arbitrary photographs, and the same caveat applies to the VLM."));

// ===== 4.6 The VLM phase =====
add(C.h2("4.6 The VLM: verification, zero-shot baseline, and QLoRA fine-tune"));
add(C.h3("4.6.1 Model verification and setup"));
add(C.para(ctx,
  "The candidate named in the project brief, **Qwen2.5-VL-3B-Instruct** {bai2025}, was verified before any run: it is published with open weights under the Qwen Research License (research use; the 3B variant, unlike the 7B, is not Apache-licensed), it is supported by current versions of the transformers library, and community reports show QLoRA fine-tuning of this class of model on a single T4. The exact weights are pinned by commit (revision 66285546d2b821cf421d4f5eb2576359d3770cd3). The model is loaded in 4-bit NF4 quantization with double quantization and float16 compute {dettmers2023}, because the T4 has no bfloat16. The VLM reads the same manifests as the CRNN, with each line image resized to the same height of 64 pixels; one fixed instruction prompt is used verbatim for every sample (“Read the Urdu text in this image and output exactly that text, with nothing added.”); generation is greedy (no sampling, no beams), the deliberate counterpart of the CRNN’s greedy CTC; and the raw generation passes through one documented cleaning rule (strip, unwrap one matching quote pair, collapse whitespace runs) before scoring, with the raw string kept beside the cleaned one in every predictions file. Scoring is the same src/evaluation code that scored the CRNN."));
add(C.h3("4.6.2 Zero-shot baseline on validation"));
add(C.para(ctx,
  "Zero-shot, the model reads poorly: on the 986-line validation split it reaches CER 0.6251 and WER 0.9673 (raw: 0.6306 / 0.9703), with only 3 lines exactly right. The dominant failure mode is the hallucinated repetition documented for this model class by the CC-OCR benchmark {yang2025}: greedy decoding locks onto one word and repeats it until the 256-token generation cap, which is why character insertions (12,544) reach 21.9% of the total reference length. The single worst line is a one-character reference (the numeral ۹) answered with a full sentence, scoring a per-sample CER of 19.0 - a live illustration of why one minus CER is never reported as accuracy. The model does, however, produce Urdu script throughout, which is what the verification step needed to establish; the capability is present but unusable without adaptation."));
add(C.h3("4.6.3 QLoRA fine-tune"));
add(C.para(ctx,
  "The fine-tune trains LoRA adapters {hu2022} of rank 16 (alpha 32, dropout 0.05) on the language-side projection layers only - 252 modules across all 36 decoder layers (q, k, v, o, gate, up, down), resolved by name at runtime - while the vision tower and every base weight stay frozen; 29,933,568 adapter parameters train in total. Labels are masked so that only the transcription tokens, never the prompt, contribute to the loss. One epoch over the 8,069 training lines at an effective batch size of 8 (batch 1 with 8-step gradient accumulation, learning rate 1e-4, 3% warmup then cosine decay, gradient clipping 1.0, seed 42) took 1,008 optimizer steps and **164.4 minutes on a Tesla T4, with a peak GPU memory of 4,467 MB** - comfortably inside the free tier. The logged loss fell from 1.63 to about 0.8 and the adapter was checkpointed every 200 steps. The test split was never opened by the training code."));
add(pngFigure(path.join(REPO, "outputs/figures/vlm_printed_train_loss.png"), 560));
add(C.caption(ctx, "Figure 3: QLoRA fine-tune of Qwen2.5-VL-3B-Instruct on the UTRSet-Real training lines (Tesla T4). Training loss per 10 optimizer steps, with the learning-rate schedule on the right axis."));
add(C.spacer());
add(C.h3("4.6.4 Fine-tuned score on validation"));
add(C.para(ctx,
  "On the same 986 validation lines, the fine-tuned model reaches **CER 0.2790 and WER 0.6253** (raw: 0.2791 / 0.6255), with 21 exact lines - a 2.2-fold CER reduction over zero-shot from 29.9 million trained parameters. The repetition failure largely disappears: character insertions fall from 12,544 to 3,152, and total emitted characters now roughly match the reference length, so the model has learned to stop. Normalized and raw scores, far apart zero-shot, now nearly coincide, because the fine-tuned model emits the corpus's own letter-variant conventions. Latency at batch size 1 is 6,359.3 ms mean (median 6,557.5 ms) with the LoRA adapter unmerged on the 4-bit base - about twice the zero-shot latency of 3,350.5 ms mean; merging the adapter would likely lower it but was not measured. Peak inference memory was 2,490 MB (zero-shot: 2,376 MB). Both runs are validation figures, used for selection; the test split remains untouched."));

// ===== 5. Comparison =====
add(C.h1("5. Comparison"));
add(C.h2("5.1 CRNN and VLM on the validation split"));
add(C.para(ctx,
  "Table 9 places the three completed measurements side by side on the 986-line validation split, the only split on which all three exist so far. Three readings follow. First, fine-tuning works: 29.9 million adapter parameters, one epoch and 164 minutes of T4 time cut the VLM's CER from 0.6251 to 0.2790 and eliminated its repetition-loop pathology, answering RQ2's direction clearly. Second, the specialist baseline still leads by a wide margin on this corpus: its validation CER of 0.0915 is about three times better than the fine-tuned VLM's, from a model 350 times smaller that answers 500 times faster. Third, the cost columns differ in kind, not degree: the CRNN is interactive (12.7 ms per line on the test run), while the fine-tuned VLM takes about 6.6 seconds per line as measured, with the adapter unmerged. These are validation figures; the final word belongs to the single test evaluation per label that is still pending."));
add(C.caption(ctx, "Table 9: All models on the UTRSet-Real validation split (986 lines), scored by the same code. The CRNN's final figure remains its test result (Table 8)."));
add(C.table(ctx,
  ["", "CRNN + CTC", "VLM zero-shot", "VLM fine-tuned (QLoRA)"],
  [
    ["Validation CER", "0.0915", "0.6251", "0.2790"],
    ["Validation WER", "not recorded at selection", "0.9673", "0.6253"],
    ["Exact lines", "—", "3 / 986", "21 / 986"],
    ["Char S / D / I", "—", "16,039 / 7,279 / 12,544", "8,684 / 4,169 / 3,152"],
    ["Trained parameters", "8,785,176 (all)", "0 (prompt only)", "29,933,568 (LoRA adapters)"],
    ["Latency, batch 1 (T4 class)", "12.7 ms (test run)", "3,350.5 ms mean", "6,359.3 ms mean, adapter unmerged"],
    ["Peak GPU memory", "2,827 MB (training)", "2,376 MB (inference)", "4,467 MB (training) / 2,490 MB (inference)"],
  ],
  [2226, 2000, 2300, 2500], { size: 18 }));
add(C.spacer());
add(C.h2("5.2 Against published results on the same corpus"));
add(C.para(ctx,
  "On UTRSet-Real, the UTRNet paper {rahman2023} reports results for a higher-resolution, purpose-designed architecture; placing its number beside this project’s would require re-scoring its outputs under the shared protocol, which has not been done, and published Urdu figures in general differ in metric definition, normalization and decoding aids {neudecker2021,baek2019}. The honest statement is that the baseline here is a competent but not state-of-the-art specialist system, which is what a baseline for a controlled comparison should be: a clean recipe with no decoding aids that the other side does not get."));
add(C.h2("5.3 Completing the comparison: the test evaluations"));
add(C.para(ctx,
  "What remains is mechanical and deliberately last: one test-split evaluation per VLM label, run only now that every choice - prompt, generation settings, cleaning rule, adapter - is frozen on validation evidence. Seeing test numbers and then changing anything would turn the test split into a second validation split, which is why these two runs close the experimental phase (Table 10). Latency and memory will be measured on the same T4 class as the CRNN's figures. One capability difference stays out of the tables but belongs in the thesis discussion: a VLM can read a whole page without a line-segmentation stage, whereas the CRNN reads one pre-segmented line; mixing segmentation into the comparison would confound reading errors with segmentation errors."));
add(C.caption(ctx, "Table 10: The final comparison table. The two pending rows await the single test evaluation per label."));
add(C.table(ctx,
  ["Model", "CER (test)", "WER (test)", "Params", "Latency (T4)", "Peak GPU mem"],
  [
    ["CRNN + CTC", "0.1002", "0.3908", "8.79 M", "12.7 ms", "2,827 MB"],
    ["VLM zero-shot", "pending", "pending", "3B class", "pending", "pending"],
    ["VLM + QLoRA", "pending", "pending", "3B class + 29.9 M trained", "pending", "pending"],
  ],
  [1900, 1300, 1300, 1900, 1300, 1326], { size: 18, center: [1, 2, 4, 5] }));
add(C.spacer());

// ===== 6. Conclusion =====
add(C.h1("6. Conclusion"));
add(C.para(ctx,
  "The experimental work of the project is nearly complete. A public printed Urdu line corpus was verified from its official source, audited on disk, and prepared with documented exclusions and a by-book validation split where none was shipped. A shared evaluation protocol was built and tested: NFKC-based normalization with evidence-backed folding of Arabic letter variants (measured on this corpus), corpus-level CER and WER with error-type counts, and rules that keep both sides of the comparison equal. A CRNN+CTC recognizer was implemented from scratch and trained, reaching test CER 0.1002 / WER 0.3908 on the 2,096 official test lines with greedy decoding and no language model. On the VLM side, Qwen2.5-VL-3B-Instruct was verified and pinned, its zero-shot baseline was measured on validation (CER 0.6251), and a QLoRA fine-tune of 29.9 million adapter parameters was trained in 164 minutes on a free T4, halving the validation CER to 0.2790 and eliminating the zero-shot repetition pathology."));
add(C.para(ctx,
  "In terms of the research questions in Section 1.4, RQ2 already has a clear direction on validation evidence: parameter-efficient fine-tuning improves the VLM dramatically. RQ1, RQ3 and RQ4 have provisional validation-split answers - the specialist CRNN currently leads on accuracy, latency and memory - but their final answers await the single test evaluation per VLM label, which is deliberately not run until nothing more will be tuned."));
add(C.para(ctx,
  "The work also produced findings that do not appear in the headline numbers. The most important is that a right-to-left script must be mirrored before a left-to-right CNN with CTC can learn it; earlier runs had stalled near CER 0.73 regardless of learning rate, normalization, batching or precision, and a controlled A/B in the project's pilot phase isolated the cause. GroupNorm, width bucketing and input standardization were each real defects fixed along the way. The dataset audit found undocumented defects (inconsistent separators, non-line crops), and the zero-shot error analysis documented the hallucinated-repetition failure mode of generative recognizers on this script, which fine-tuning then removed."));
add(C.para(ctx,
  "**Limitations.** The reported figures are in-domain for clean, pre-segmented book-scan lines; they are not claimed to transfer to arbitrary documents or photographs. The corpus carries documented label noise, including thirty transcriptions shared between train and test, so small differences between models will not be meaningful. The VLM's accuracy figures so far are validation figures, and its latency was measured with the LoRA adapter unmerged on the 4-bit base, which overstates the latency a merged deployment would show. The scope was narrowed to printed text on 8 December 2026; the handwritten domain's artifacts remain in the project log but are not part of this study."));
add(C.para(ctx,
  "**Next steps.** (1) Run the two test evaluations - zero-shot and fine-tuned, once each - on the same T4 class, completing Table 10. (2) Write the error-profile comparison (RQ4) from the test predictions. (3) Write the thesis from the material in this report, the experiment log and the dataset card, with the threats to validity set out here."));

add(C.referenceList(ctx));

C.save(C.buildDocument({ headerText: "Semester Project Report — Urdu Text Recognition", children }), out);
