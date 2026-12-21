# ECE 364 course notes (archived, Fall 2026)

Review notes for **ECE 364 — Programming Methods for Machine Learning** (University of Illinois, Fall 2026), published as a [Quartz 5](https://quartz.jzhao.xyz/) site at `notes.vops.ch/364`. The notes are organized by topic (tensors and matrix calculus through CNNs, RNNs, Transformers and self-supervised learning), with two review sections that work the course's past exams.

**Status: archived.** The semester is over and the content is no longer updated.

## Layout

```
content/          the notes (Markdown with Obsidian wikilinks; also opens as an Obsidian vault)
  index.md        home page and course map
  lectures.md     lecture -> topic pages
  1-… to 10-…     one folder per unit; 6-review-foundations and 9-review-deep-learning are the review sections
  images/         lecture figures
quartz/           the Quartz engine, plus custom styles in quartz/styles/custom.scss
quartz.config.yaml, quartz.ts   site configuration and Explorer ordering
Dockerfile, docker-compose.yml  self-hosting
```

## Build

Requires Node ≥ 22 and npm ≥ 10.9.

```bash
npm ci
npx quartz plugin install --from-config
npx quartz build --serve      # http://localhost:8080
```

`npx quartz build` alone writes the static site to `public/`.

## Hosting

See [HOWTO-ece364.md](HOWTO-ece364.md) for the Docker / Portainer setup and the web-server rewrite rule Quartz needs.

## License

Quartz is MIT-licensed (see `LICENSE.txt`).
