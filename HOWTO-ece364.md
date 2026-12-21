# ECE 364 notes site — how to build, preview and host

This folder is a **Quartz 5** site (`quartz.config.yaml`, `quartz.ts`, `content/`, `quartz/styles/custom.scss`) — the same setup as the ECE 329 site. The notes are archived (Fall 2026) and no longer updated.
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

Opening `public/index.html` from disk (file://) does not work — search, graph and previews fetch JSON over HTTP. `configuration.baseUrl` in `quartz.config.yaml` is `notes.vops.ch/364` (used only for the sitemap and social previews). External requests at page load: Google Fonts and jsdelivr (KaTeX CSS); analytics are off.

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
content/6-review-foundations/          Review I (units 1-3): the four past first exams worked, review by problem type, formula sheet,
                                       T/F bank, practice problems, Spring-only topics, errata
content/7-transformers/                L18-L21: embeddings, tokenization, seq2seq RNNs, attention, the Transformer, paper guide,
                                       PyTorch's Transformer layers, text classification with <CLS>, Vision Transformer
content/8-diffusion-models/            beyond the lectures: diffusion / score-based image generation, sourced from papers
content/9-review-deep-learning/        Review II (units 4, 5, 7): same shape as Review I (parts of the past exams on topics the course
                                       did not cover are kept in place and marked [skipped]), plus L23 (the review lecture and its
                                       learning objectives)
content/10-self-supervised-learning/  L25: self-supervised learning, pretext tasks, pre-training and linear probes, foundation models,
                                       contrastive learning (triplet, InfoNCE, SimCLR, CLIP, DINO)
content/images/                        lecture figures, named lNN-<name>.png after the notebook folder they came from
```

The site is organized by topic, not by lecture; `lectures.md` maps back. Lecture numbers are the `py-complete/LectureN` folder numbers (the CNN notebooks call themselves Lectures 17 and 18 in their headers). The Explorer order (topic units by folder prefix, the two review folders last, pages in course order) is set in `quartz.ts`. The review folders were called `6-midterm-1` and `9-midterm-2` until the archive; every moved page keeps its old path in `aliases`, so old links redirect.

## 4. Writing conventions

- **Topic pages**: frontmatter `title`, `description`, `tags` (`topic` plus a unit tag `foundations | calculus | linear-models | training | deep-nets | transformers | diffusion | self-supervised`), `aliases`. Review pages are tagged `review`. Then an italic meta line (lectures, unit, prerequisites), `> [!abstract] In one breath`, `## What it is`, `## What you should know` (the review checklist), topic sections with math, figures and notebook code, `> [!trap]` and `> [!exam]` callouts, `## PyTorch docs`, and `Related:` as the last line.
- **Code** comes from the lecture notebooks (trimmed); printed output only where the notebook printed it or it can be derived by hand.
- **PyTorch links**: `https://docs.pytorch.org/docs/stable/generated/<full.name>.html` for APIs, `.../stable/<page>.html#<anchor>` for topic pages.
- **Math**: `$…$` inline, `$$…$$` on their own lines (prefixed with `> ` inside callouts). No macros; inside tables use `\lvert…\rvert` and `\mid`, never a bare `|`.
- **Links** with full paths: `[[3-linear-models/ridge-regression|ridge regression]]`; inside tables escape the pipe: `[[3-linear-models/ridge-regression\|ridge]]`.
- **Callouts**: `definition`, `key`, `recipe`, `trap`, `exam`, `intuition`, `derivation`, `example`, plus Obsidian's own; exam pages use `question` and folded `solution`. Never a blank line inside a callout.
- **Figures** are inline SVG blocks (`<figure class="cs-fig">…</figure>`, one line each) that follow the light/dark theme; the scripts that generated them are not kept in the repository (they are in git history). Lecture PNGs are embedded with `![[l05-forward-pass.png|caption]]` and get a light card in dark mode (`custom.scss`).
