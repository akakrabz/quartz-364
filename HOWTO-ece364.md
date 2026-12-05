# ECE 364 notes site — how to build, preview, host and extend

This folder is a **Quartz 5** site (`quartz.config.yaml`, `quartz.ts`, `content/`, `quartz/styles/custom.scss`) — the same setup as the ECE 329 site.
The notes are plain Markdown with Obsidian-style wikilinks and callouts, so `content/` also opens directly as an Obsidian vault.

## 1. Build and preview (first time)

Requirements: Node ≥ 22, npm ≥ 10.9, internet access for the two install steps.

```bash
cd ~/"Nextcloud/Notes/ECE 364/quartz-364"
npm ci                        # Quartz's own dependencies
npx quartz plugin install --from-config   # clones + builds the plugins listed in quartz.config.yaml, writes quartz.lock.json
npx quartz build --serve      # http://localhost:8080  (rebuilds on save)
```

`npx quartz build` alone writes the static site to `public/`; add `-c $(nproc)` to parse with every core. Plain `npx quartz plugin install` only reinstalls from `quartz.lock.json`, which git does not track, so on a fresh clone it prints a warning and installs nothing — the build then fails with `Could not resolve "./.quartz/plugins"`. Use `--from-config` as above (or `npm run install-plugins`, which is what the Docker builder runs).

## 2. Hosting

### Docker / Portainer (what `docker-compose.yml` does)

Two services, exactly as for the 329 site:

- **builder** (`node:22-bookworm`) clones `https://github.com/akakrabz/quartz-364.git` into a volume, checks `master` every `SYNC_INTERVAL` (300 s), and rebuilds whenever the branch moves. It builds into a staging folder and swaps it in, so a failed build leaves the previous site serving (on the very first deploy there is no previous site).
- **web** (`nginx:1-alpine`) serves the built site on **port 8364** with the one rewrite rule Quartz needs.

Deploy: Portainer › Stacks › Add stack › paste `docker-compose.yml` (or `docker compose up -d`), and point the reverse proxy for `quartz-364.vops.ch` at port 8364. Publishing is then just `git push`. Needs Docker Compose ≥ 2.23.1 (inline `configs.content`).

### Any static web server

Quartz emits `page.html` files but links to them **without** the extension, and folders with a trailing slash. The server must try `$uri`, then `$uri.html`, then `$uri/`:

```nginx
location / {
    try_files $uri $uri.html $uri/ =404;
}
error_page 404 /404.html;
```

Opening `public/index.html` from disk (file://) does not work — search, graph and previews fetch JSON over HTTP. `configuration.baseUrl` in `quartz.config.yaml` is `quartz-364.vops.ch` (used only for the sitemap and social previews). External requests at page load: Google Fonts and jsdelivr (KaTeX CSS); analytics are off.

## 3. Layout

```
content/index.md                       home + course map
content/lectures.md                    lecture -> topic pages table
content/1-foundations/                 L1-L2: what ML is, tensors, storage and views, indexing, broadcasting, linear algebra
content/2-calculus-and-optimization/   L3-L6: gradients, matrix calculus, optimization, gradient descent, graphs, backprop, autograd
content/3-linear-models/               L7-L9, L11: linear, multiple, basis-function and ridge regression; logistic, BCE, multi-class
content/4-pytorch-training/            L10-L11, L14, L22: nn.Module, losses, optimizers, schedulers, training loop, data, splits, GPU,
                                       underfitting vs overfitting, TensorBoard logging
content/5-deep-networks/               L14-L17: MLPs, activations, CNNs (conv, pooling, architectures, Inception, ResNet, FCN/U-Net,
                                       segmentation, augmentation, batch norm, dropout), RNNs, LSTM/GRU
content/6-midterm-1/                   the four past Midterm 1s worked, review by problem type, formula sheet, T/F bank, practice, errata
content/7-transformers/                L18-L21: embeddings, tokenization, seq2seq RNNs, attention, the Transformer, paper guide,
                                       PyTorch's Transformer layers, text classification with <CLS>, Vision Transformer
content/8-diffusion-models/            beyond the lectures (on request): diffusion / score-based image generation, sourced from papers
content/9-midterm-2/                   same shape as 6-midterm-1: the four past Midterm 2s worked (parts outside the Fall 2026 scope kept
                                       in place and marked), review by problem type, formula sheet, T/F bank, practice, skipped topics,
                                       errata; plus L23 (the in-class review and the learning objectives). The hub ends with the record
                                       of what was announced for the Fall 2026 exam (logistics, scope, format, formula sheet, hints)
content/10-self-supervised-learning/  L25: self-supervised learning, pretext tasks (jigsaw, rotations, missing words), pre-training
                                       and linear probes, foundation models, contrastive learning (triplet, InfoNCE, SimCLR, CLIP, DINO)
content/images/                        lecture figures, named lNN-<name>.png after the notebook folder they came from
tools/                                 spec, checkers, figure generators (see §5)
```

The site is organized by topic, not by lecture; `lectures.md` maps back. Lecture numbers are the `py-complete/LectureN` folder numbers (the CNN notebooks call themselves Lectures 17 and 18 in their headers). The Explorer order (topic units by folder prefix, exam folders last, pages in course order) is set in `quartz.ts`: add new pages to its list.

The two exam sections are kept parallel: the same hub sections in the same order (In one breath; The past exams, worked; Where the points have been; If you only have an hour; Review by problem type; Sources), the same page order in the Explorer and on the home page (exams, reviews, formula sheet, T/F bank, practice, Spring-only or skipped topics, errata; Midterm 2's Lecture 23 page last), and the same titles with the exam's name in them. Anything about one semester's exam (date, what was announced) goes in the hub's italic first line or, for Midterm 2, in its last section "Fall 2026: what was announced", written in the past tense.

## 4. Writing conventions (so new pages match)

`tools/SPEC.md` is the full spec every page was written to; the short version:

- **Topic pages**: frontmatter `title`, `description`, `tags` (`topic`, a unit tag `foundations | calculus | linear-models | training | deep-nets | transformers | self-supervised`, and `midterm-1` for Lectures 2-9 or `midterm-2` for Lectures 10-11 and 14-21; Lecture 25 pages have no exam tag), `aliases`. Exam pages are tagged `exam` plus `midterm-1` or `midterm-2`. Then an italic meta line (lectures, unit, prerequisites), `> [!abstract] In one breath`, `## What it is`, `## What you should know` (the review checklist), topic sections with math, figures and notebook code, `> [!trap]` and `> [!exam]` callouts, `## PyTorch docs`, and `Related:` as the last line.
- **Code** comes from the lecture notebooks (trimmed); printed output only where the notebook printed it or it can be derived by hand. Comments of 7 words or fewer.
- **PyTorch links**: `https://docs.pytorch.org/docs/stable/generated/<full.name>.html` for APIs, `.../stable/<page>.html#<anchor>` for topic pages (e.g. `data.html#torch.utils.data.DataLoader`). Note `nn.Flatten` lives at `generated/torch.nn.modules.flatten.Flatten.html`.
- **Math**: `$…$` inline, `$$…$$` on their own lines (prefixed with `> ` inside callouts). No macros; inside tables use `\lvert…\rvert` and `\mid`, never a bare `|`.
- **Links** with full paths: `[[3-linear-models/ridge-regression|ridge regression]]`; inside tables escape the pipe: `[[3-linear-models/ridge-regression\|ridge]]`.
- **Callouts**: `definition`, `key`, `recipe`, `trap`, `exam`, `intuition`, `derivation`, `example`, plus Obsidian's own; exam pages use `question` and folded `solution`. Never a blank line inside a callout.
- **Figures**: inline SVG blocks (`<figure class="cs-fig">…</figure>`, one line), generated by `tools/figs_<unit>.py` — plots with `tools/mplfig.py` (matplotlib; draw with its INK/ACCENT/ACCENT2/HI/MUTED colours and they follow the light/dark theme), diagrams with `tools/figlib.py`. A page marks a figure with `<!-- fig:NAME -->`; `python3 tools/assemble.py content/<page>.md` inlines it on the next line (`tools/figs_exam.py` inlines its own, including markers inside callouts). Lecture PNGs are embedded with `![[l05-forward-pass.png|caption]]` and get a light card in dark mode (`custom.scss`).

## 5. Checking without building

```bash
python3 tools/check.py content node_modules/katex/dist/katex.min.js   # links, anchors, embeds, KaTeX (strict), frontmatter, callouts, tables
python3 tools/check_doclinks.py PYTORCH/docs/source VISION/docs/source # every docs.pytorch.org link vs the docs sources
for f in tools/figs_*.py; do python3 "$f"; done; python3 tools/assemble.py   # regenerate and re-inline all figures
python3 -B tools/verify_mt2.py                                           # recompute every Midterm 2 answer and the L21-22 numbers (numpy)
python3 -B tools/verify_mt2_torch.py "<Notes>/ECE 364/py-complete/Lecture21/L21_Beyond_Sequence_Transduction.ipynb"   # same, run with PyTorch
```

`verify_mt2_torch.py` needs PyTorch (`pip install torch`; written with 2.15, CPU is enough). With the notebook path it also executes the Lecture 21 class definitions as written and checks their shapes and parameter counts; nothing is trained. `tools/read_tfevents.py <logdir> <out.json>` reads TensorBoard event files without TensorFlow (it produced `tools/l22_logs.json` from `py-complete/Lecture22/logs`, which `tools/figs_training_b.py` plots).

`check.py` needs PyYAML and a KaTeX copy (present after `npm ci`). `check_doclinks.py` needs sparse clones of the docs sources matching the "stable" docs:

```bash
git clone --depth 1 --filter=blob:none --sparse -b release/2.14 https://github.com/pytorch/pytorch && git -C pytorch sparse-checkout set docs/source
git clone --depth 1 --filter=blob:none --sparse -b release/0.29 https://github.com/pytorch/vision && git -C vision sparse-checkout set docs/source
```

## 6. What's here

Build 8, 2026-12-05 — Lecture 25, self-supervised learning (Lecture 24 was Midterm 2).

- **New unit** `content/10-self-supervised-learning/` (index + 4 topic pages), from `py-complete/Lecture25/L25_Self_Supervised_Learning.ipynb`: `self-supervised-learning` (the three paradigms, pretext task and supervisory signal, why, the two-stage recipe), `pretext-tasks` (jigsaw puzzles, rotations, missing and next words, the lecture exercise with this site's suggested answers, what makes a good pretext task), `pretraining-and-linear-probes` (backbone, task-specific head, linear probe as logistic regression on frozen features, freezing vs fine-tuning, foundation models), `contrastive-learning` (anchor/positive/negative, triplet loss, InfoNCE / NT-Xent, SimCLR, CLIP, DINO). Unit tag `self-supervised`; no exam tag (no exam scope has been announced for this material). The folder sorts after `8-diffusion-models` and before the exam folders; the home page lists it there too.
- **Sources.** The notebook is text only (no code cells, no outputs) and shows three figures, copied as `content/images/l25-jigsaw.jpg`, `l25-rotations.png`, `l25-contrastive.jpg` (two from the cited papers, one from V7 Labs' guide). No Lecture 25 recording was in `transcript/` (newest file: Nov 13), so the pages have no **From the lecture** sections; add them when a transcript appears. Details beyond the notebook are in callouts or sentences marked "from the paper": jigsaw geometry and the 1,000-permutation set (Noroozi and Favaro), the rotation ablation and best block (Gidaris et al.), and the SimCLR, CLIP and DINO facts, each read from the arXiv PDFs the notebook links. The triplet and InfoNCE losses are not in the notebook and are marked so. The notebook dates the jigsaw paper 2017; the page gives arXiv March 2016.
- **Code.** The three PyTorch snippets (rotation batch, linear probe, NT-Xent) are this site's, built from APIs of earlier lectures, and say so; PyTorch is not installed where they were written, so their index arithmetic is mirrored in numpy in `tools/verify_ssl.py`. The linear-probe page warns that torchvision's ResNet-18 weights are supervised.
- **Figures:** 4 new (`tools/figs_ssl.py`: the three paradigms, pre-train then probe, the triplet in feature space, the temperature plot computed from the worked InfoNCE example).
- **Also changed:** `lectures.md` (rows 24 and 25), home page (unit 10 section, description), `quartz.ts` (four slugs), `what-is-machine-learning` (its alias "self-supervised learning" moved to the new unit; links to it), `data-augmentation` (Related), `tools/SPEC.md`, this file.
- **Checked:** `tools/check.py` passes on 114 pages (2,589 links, 8,371 KaTeX expressions); `python3 -B tools/verify_ssl.py` recomputes every number on the new pages (41 checks, ends with ALL OK). `check_doclinks.py` was not run (no docs clones here); the new PyTorch links are `torch.rot90`, `torch.repeat_interleave`, `torch.randperm`, `torch.nn.Identity`, `nn.Module.requires_grad_`/`eval`, `torch.no_grad`, `nn.TripletMarginLoss`, `F.cosine_similarity`, `F.normalize`, `F.cross_entropy`, `Tensor.fill_diagonal_`, `transforms.v2.RandomResizedCrop`/`ColorJitter` and the transfer-learning tutorial. No independent review; the Quartz build was not run. The final-project folder (`homework/Final/`) appeared at the same time and has no page.

Build 7, 2026-11-22 — the Midterm 2 section settled after the exam (Tue Nov 17, 2026). Organisation and wording only: no mathematics, solution or number changed, and no file or folder was renamed.

- **Parallel to Midterm 1.** The Midterm 2 hub has the Midterm 1 hub's sections in the same order (In one breath; The past exams, worked; Where the points have been; If you only have an hour; Review by problem type; Sources). What was announced for the Fall 2026 exam (logistics, scope, format and formula sheet, every hint flagged in class) is gathered after them in one section, "Fall 2026: what was announced", in the past tense; the anchors `#scope`, `#format-and-formula-sheet` and `#everything-flagged-in-class` still resolve. The home page lists the two sections together (Midterm 1, then Midterm 2, the same three lines; Midterm 2 adds Lecture 23), and the Explorer order in `quartz.ts` puts `lecture-23-review` after the pages the two folders share. Three Midterm 1 pages whose titles had no exam name got one ("Midterm 1 true/false bank", "Midterm 1 practice problems", "Typos and slips in the Midterm 1 sources"), and the Midterm 1 hub links to Midterm 2. The pages of Lectures 10–11 and 14–21 (36 topic pages and the unit 4, 5 and 7 index pages; not the two Lecture 22 pages) are tagged `midterm-2`, as Lectures 1–9 are tagged `midterm-1`.
- **Countdown retired.** The four exams are "past exams", not "practice exams", everywhere (22 topic-page callouts are now "On the past Midterm 2 exams"). Fall 2026 specifics are in the past tense on the hub, the Lecture 23 page (its "Using this in the days left" plan was removed; the write-up and the 40 learning objectives stay), the formula-sheet page (one callout for the Fall 2026 sheet as described in class; "Expect it on the sheet" became "Given on the sheet"), the four exam pages, skipped topics (retitled), errata, the T/F bank, five review pages, the home page, `lectures.md`, the unit 4, 5 and 7 index pages, and the lecture notes of 12 topic pages (their "Said in class" callouts, and a few lines that spoke of the exam or of later lectures as still to come). `tools/SPEC.md` has the conventions.
- **Checked:** `tools/check.py` passes on 109 pages (2,488 links, 8,219 KaTeX expressions, the same expression count as Build 6) and `tools/verify_mt2.py` passes. Compared with a copy of `content/` taken before editing, no math expression, code block, inline code or figure differs on any page; the numbers that differ in the prose are dates, years and lecture or folder numbers in new wording and links, and those of the removed plan. A search of `content/` for wording that treats Midterm 2 as still to come finds only quotations inside the record.
- **Not known, not done:** what was on the Fall 2026 exam, the scores and the formula sheet itself are not in the course folder, and the site says nothing about them. No independent review of the rewording; the Quartz build was not run here; `tools/verify_mt2_torch.py` was not re-run (nothing it checks was edited).

Build 6, 2026-11-13 — Lecture 23, the Midterm 2 review.

- **New page** `content/9-midterm-2/lecture-23-review.md`, from the Nov 12 recording (`transcript/695158383 …`) and `py-complete/Lecture23/L23_Midterm_2_Review.ipynb`: what was said about the exam, the notebook's 40 learning objectives (five blocks) each mapped to its page, how the class time was spent, the points made while reviewing PyTorch classes, Transformers and CNNs, and the two questions students asked. The notebook restates Lectures 10–21 and reuses their figures, so no topic page changed and no figure was added.
- **Folded into existing pages:** the Midterm 2 hub (logistics, scope confirmation, format, eleven new rows in "Everything flagged in class", sources), the formula-sheet page (his Nov 12 list of what the note sheet holds; the receptive field is on it), Fall 2025 Problem 4 (the one problem he recommended by name), `lectures.md` (row 23) and the Explorer order in `quartz.ts`.
- **Checked:** `tools/check.py` passes on 109 pages (2,479 links, 8,219 KaTeX expressions). Statements on the new page come from the transcript or the notebook; quoted phrases were copied from the transcript. One slip in the lecture is marked on the page ("Homework 7" for the Yahoo Answers classifier, which is in this semester's Homework 6).
- **Not done:** no independent review of the new page; the Quartz build was not run here. **Still missing from the course folder:** the note sheet itself and the Nov 11 announcement email. If the notebook is re-uploaded with corrected lecture numbers, nothing here depends on the old numbers.

Build 5, 2026-11-10 — Lectures 21–22 and the Midterm 2 section.

- **Lecture 21** (unit 7, three new pages): PyTorch's `nn.TransformerEncoderLayer` / `nn.TransformerDecoderLayer`, text classification with a `<CLS>` token, the Vision Transformer. **Lecture 22** (unit 4, two new pages and one extended): underfitting vs overfitting, TensorBoard and logging, and the `MultiStepLR` experiment on the schedulers page. All six have a **From the lecture** section from the two new transcripts (recordings of Nov 5 and Nov 10, 2026). The Lecture 22 tables and curves are read from the notebook's TensorBoard logs (`tools/read_tfevents.py` → `tools/l22_logs.json`); Lecture 21 results are read off the notebook's saved plots.
- **Midterm 2 section** (`content/9-midterm-2/`, 16 pages): hub with the scope and format announced on Nov 10 (HW 4–6; Lectures 10–11 and 14–21; formula sheet provided; Lecture 22 not tested), the four practice exams worked problem by problem with folded solutions, six review-by-type pages, formula sheet, 50-item T/F bank (36 real items), 10 practice problems, skipped topics, errata. Of the HW 4–6 items, only those that add something the practice exams lack are used as drills (HW5 1(a)–(c) and 2(a)–(c), HW6 2(d)), each with a full statement and a scripted check. The parts on the course staff's skip list are kept in their place on each exam page and marked **[skipped]**, with the statement, the official answer and a one-line reason; they are left out of the review pages and the T/F bank. 22 existing topic pages gained an **On the Midterm 2 practice exams** callout.
- **Verification:** every exam answer and every number on the new pages is recomputed in `tools/verify_mt2.py` (numpy) and, where it is PyTorch behaviour, in `tools/verify_mt2_torch.py` (run with PyTorch 2.15 on CPU, including the Lecture 21 class definitions executed as written). No official final answer was found wrong; code slips in the Spring keys and two notebook quirks are on the Midterm 2 errata page. The models themselves were not retrained.
- Totals: 108 pages (67 topic pages), 13 new figures (`tools/figs_tf_d.py`, `figs_training_b.py`, `figs_exam2.py`), 1 new lecture image, 814 PyTorch-doc links (287 distinct; the 12 new ones were checked against the 2.14 / torchvision 0.29 docs sources), 2,369 links and 8,169 KaTeX expressions passing `check.py`.
- **Not done:** the Quartz build was not run here. The Nov 12 review lecture is not in `transcript/` yet; when it is, its exam hints belong on the Midterm 2 hub ("Everything flagged in class") and this semester's formula sheet on the formula-sheet page.

Build 4, 2026-11-05 — class recordings integrated: 26 topic pages (Lectures 14–20) gained a **From the lecture** section (main points, calculation shortcuts, analogies, exam hints; format in `tools/SPEC.md`), from the 8 transcripts in `transcript/`; every item traced to a transcript and every number recomputed in an independent review. New `content/9-midterm-2/` page with the announced scope and all exam hints.

Build 3, 2026-10-30 — Lectures 1–20, Midterm 1, and unit 8 (diffusion models, on request).

- **Lectures 19–20** (unit 7): sequence-to-sequence RNNs, attention, the Transformer (Skinny → Medium → Full), LayerNorm and FFN, positional encoding, multi-head attention, and a section-by-section guide to *Attention Is All You Need* (checked against the arXiv v7 text via Exa). Results come from the saved `.npy` files; dataset statistics were recomputed on `eng-fra.txt`.
- **Unit 8, diffusion models** (beyond the lectures): forward diffusion, reverse-time SDE and score matching, DDPM, fast sampling, guidance and latent diffusion, flow matching, modern image generators (as of October 2026). Sourced from the papers and official model cards via Exa; NumPy toys in `tools/diffusion_toy.py` and `tools/flow_toy.py` (all figures computed, not copied).
- `tools/mplfig.py` now compacts SVGs (short ids, rounded coordinates, hoisted marker styles); scatter figures draw at most ~1,200 points per panel.
- Totals: 87 pages (62 topic pages), 115 figures, 748 PyTorch-doc links (275 distinct, all checked), 1,597 links and 6,763 KaTeX expressions passing `check.py`. Every new page was reviewed independently.

Build 2, 2026-10-25 — Lectures 1–18 and Midterm 1. (Build 2 added unit 7, Transformers: Lecture 18's embeddings and tokenization pages, 4 figures in `tools/figs_transformers.py`; the vocabulary-size table on the tokenization page was computed by running the notebook's preprocessing on `reviews.csv`.)

Build 1, 2026-10-20 — Lectures 1–17 and Midterm 1.

- **46 topic pages** in five units (6 + 8 + 8 + 8 + 16), each with *In one breath*, *What you should know*, worked examples, code from the lecture notebooks, traps, exam notes and a *PyTorch docs* list; plus unit index pages, a lecture → topic map, and the home page.
- **Midterm 1 section** (16 pages), built from the earlier Exam 1 guide and the four past exams with solutions: each exam worked problem by problem with folded solutions, six review-by-type pages, formula sheet, 34-item T/F bank, 10 practice problems, Spring-only topics, and the typos found in the official keys and lectures.
- **71 figures** (tools/figs_*.py) and 32 lecture images; **402 links to the PyTorch docs** (249 distinct), all checked against the 2.14 / torchvision 0.29 docs sources or fetched.
- **Verification:** `tools/check.py` passes on all 69 pages (1,241 links and anchors, 4,619 KaTeX expressions). Every unit and the exam section were then reviewed independently against the notebooks and exam PDFs, with arithmetic recomputed; the reviews fixed 58 statements, and no exam answer changed.
- **Not done here:** PyTorch could not be installed where the site was written, so no code was re-run: code and printed outputs come from the notebooks or are derived by hand. The Quartz build itself was not run (npm registry unreachable) — run §1 once before relying on the deployment. Homework claims (HW 1–3) follow the Exam 1 guide; the HW PDFs were not used.

