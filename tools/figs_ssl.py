#!/usr/bin/env python3
"""Figures for unit 10 (Lecture 25, self-supervised learning). Run: python3 -B tools/figs_ssl.py

Writes tools/figs/ssl-*.html; then python3 tools/assemble.py content/10-self-supervised-learning/<page>.md
The diagrams follow the Lecture 25 notebook's text; the one plot is computed from the worked example
on the contrastive-learning page (the numbers are rechecked in tools/verify_ssl.py).
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from figlib import SVG  # noqa: E402
from mplfig import ACCENT, HI, INK, MUTED, FIGS, plt, save  # noqa: E402

MONO = "'JetBrains Mono','IBM Plex Mono',ui-monospace,monospace"


def write(name, html):
    os.makedirs(FIGS, exist_ok=True)
    with open(os.path.join(FIGS, name + ".html"), "w") as f:
        f.write(html.replace("\n", " ") + "\n")


def arrow(s, x1, y1, x2, y2, color="currentColor", width=1.5, dash=None):
    s.line(x1, y1, x2, y2, color=color, width=width, dash=dash)
    v = np.array([x2 - x1, y2 - y1], float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array([x2, y2])
    a, b = tip - 7 * v + 3.5 * n, tip - 7 * v - 3.5 * n
    s.add(f'<path d="M{tip[0]:.1f},{tip[1]:.1f} L{a[0]:.1f},{a[1]:.1f} L{b[0]:.1f},{b[1]:.1f} Z" fill="{color}"/>')


def box(s, cx, cy, w, h, label, sub=None, fill=None, stroke="currentColor", size=13, dash=None, mono=False):
    s.rect(cx - w / 2, cy - h / 2, w, h, rx=6, stroke=stroke, fill=fill or "var(--paper)",
           fill_opacity=0.14 if fill else None, dash=dash)
    font = MONO if mono else "inherit"
    if sub:
        s.text(cx, cy - 8, label, size=size, font=font)
        s.text(cx, cy + 9, sub, size=size - 2.5, color="var(--muted)")
    else:
        s.text(cx, cy, label, size=size, font=font)


# ---------------------------------------------------------------- 1. three paradigms
def paradigms():
    s = SVG(760, 250, font_size=13)
    cols = [(130, "supervised", "you have x and y"),
            (380, "unsupervised", "you have x only"),
            (630, "self-supervised", "you have x only; y is computed from x")]
    for cx, name, note in cols:
        s.text(cx, 20, name, size=15, weight=600)
        s.text(cx, 40, note, size=12, color="var(--muted)")
    # supervised
    box(s, 70, 100, 84, 42, "image x")
    box(s, 190, 100, 110, 42, "label y", "typed in by a person", fill="var(--accent)", stroke="var(--accent)")
    box(s, 130, 195, 170, 42, "model learns x → y")
    arrow(s, 75, 121, 112, 174)
    arrow(s, 185, 121, 148, 174)
    # unsupervised
    box(s, 380, 100, 84, 42, "image x")
    box(s, 380, 195, 190, 42, "model finds structure", "clusters, new samples")
    arrow(s, 380, 121, 380, 174)
    # self-supervised
    box(s, 560, 100, 84, 42, "image x")
    box(s, 690, 100, 130, 42, "rotate x by 90°", "pretext label y = 1", fill="var(--hi)", stroke="var(--hi)")
    arrow(s, 602, 100, 625, 100, color="var(--hi)")
    box(s, 632, 195, 190, 42, "model learns x′ → y", "with supervised tools")
    arrow(s, 690, 121, 652, 174)
    s.line(255, 60, 255, 230, color="var(--muted)", width=1, dash="3 4")
    s.line(505, 60, 505, 230, color="var(--muted)", width=1, dash="3 4")
    write("ssl-paradigms", s.figure(
        "<b>Where self-supervised learning sits.</b> Like unsupervised learning it needs no annotation; "
        "like supervised learning it trains on (input, target) pairs, because a <i>pretext task</i> computes "
        "the target from the input itself (here: which rotation was applied).",
        alt="Supervised, unsupervised and self-supervised learning compared"))


# ---------------------------------------------------------------- 2. pre-train, then probe
def pretrain_probe():
    s = SVG(760, 300, font_size=13)
    s.text(20, 22, "1 · pre-training on a pretext task (lots of unlabelled data)", size=14, weight=600, anchor="start")
    box(s, 85, 75, 130, 40, "unlabelled images", "millions, no labels")
    box(s, 245, 75, 120, 40, "rotate by k·90°", "label = k")
    box(s, 420, 75, 150, 46, "backbone", "conv layers", fill="var(--accent)", stroke="var(--accent)")
    box(s, 580, 75, 100, 40, "pretext head", "4 outputs")
    box(s, 700, 75, 80, 40, "loss", "k = ?")
    arrow(s, 150, 75, 185, 75)
    arrow(s, 305, 75, 345, 75)
    arrow(s, 495, 75, 530, 75)
    arrow(s, 630, 75, 660, 75)
    s.text(20, 160, "2 · downstream task (a small labelled data set)", size=14, weight=600, anchor="start")
    box(s, 85, 215, 130, 40, "labelled images", "e.g. bird species")
    box(s, 420, 215, 150, 46, "same backbone", "frozen: no updates", fill="var(--accent)", stroke="var(--accent)", dash="5 4")
    box(s, 580, 215, 100, 40, "linear probe", "one nn.Linear", fill="var(--hi)", stroke="var(--hi)")
    box(s, 700, 215, 80, 40, "loss", "species?")
    arrow(s, 150, 215, 345, 215)
    arrow(s, 495, 215, 530, 215)
    arrow(s, 630, 215, 660, 215)
    arrow(s, 420, 98, 420, 192, color="var(--accent)", dash="4 4")
    s.text(428, 145, "copy the trained weights", size=12, color="var(--accent)", anchor="start")
    s.text(580, 98 + 15, "thrown away", size=11.5, color="var(--muted)")
    s.text(580, 262, "only these weights train", size=11.5, color="var(--hi)")
    write("ssl-pretrain-probe", s.figure(
        "<b>How self-supervision is used.</b> Stage 1 trains a backbone on a pretext task where labels cost "
        "nothing. Stage 2 keeps the backbone, drops the pretext head, and fits a small task-specific head on "
        "the backbone's features: with one linear layer this is a <i>linear probe</i>, i.e. multi-class logistic "
        "regression on learned features. Fine-tuning would also let the backbone change in stage 2.",
        alt="Two-stage diagram: pretext pre-training of a backbone, then a linear probe on the frozen backbone"))


# ---------------------------------------------------------------- 3. the triplet in feature space
def triplet():
    s = SVG(760, 300, font_size=13)
    # left panel: before
    def panel(ox, title, a, p, n, note):
        s.rect(ox, 30, 340, 230, rx=8, stroke="var(--muted)", width=1)
        s.text(ox + 170, 18, title, size=14, weight=600)
        A, P, N = [(ox + 20 + 300 * u, 50 + 190 * (1 - v)) for (u, v) in (a, p, n)]
        s.line(*A, *P, color="var(--accent)", width=1.6, dash="5 4")
        s.line(*A, *N, color="var(--hi)", width=1.6, dash="5 4")
        s.circle(*A, 9, stroke="currentColor", fill="var(--paper)")
        s.circle(*P, 9, stroke="var(--accent)", fill="var(--accent)", fill_opacity=0.35)
        s.circle(*N, 9, stroke="var(--hi)", fill="var(--hi)", fill_opacity=0.35)
        s.text(A[0], A[1] + 22, "anchor f(a)", size=12.5)
        s.text(P[0], P[1] - 20, "positive f(p)", size=12.5, color="var(--accent)")
        s.text(N[0], N[1] - 20, "negative f(n)", size=12.5, color="var(--hi)")
        s.text(ox + 170, 278, note, size=12, color="var(--muted)")
        return A, P, N
    panel(20, "before training", (0.25, 0.30), (0.80, 0.70), (0.42, 0.62), "the negative is closer than the positive")
    panel(400, "after training", (0.30, 0.35), (0.42, 0.52), (0.88, 0.80), "pulled together, pushed apart")
    write("ssl-triplet", s.figure(
        "<b>What contrastive training does to the features</b> (schematic, 2-D for drawing). The encoder maps "
        "each image to a vector. Training makes the distance from the anchor to its augmented copy (positive) "
        "small and the distance to the other image (negative) large, so images of the same thing end up in "
        "the same region of feature space.",
        alt="Feature space before and after contrastive training: the positive moves toward the anchor, the negative away"))


# ---------------------------------------------------------------- 4. temperature in the InfoNCE example
def temperature():
    sims = np.array([0.9, 0.1, -0.2])            # positive first, then two negatives
    taus = np.linspace(0.05, 2.0, 400)
    loss = [-(sims[0] / t) + math.log(np.exp(sims / t).sum()) for t in taus]
    prob = [math.exp(-l) for l in loss]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.7))
    a1.plot(taus, prob, color=ACCENT)
    a1.set_ylim(0, 1.02)
    a1.set_title("softmax probability of the positive", fontsize=10)
    a2.plot(taus, loss, color=HI)
    a2.set_ylim(0, 1.0)
    a2.set_title("loss  $-\\log$ (that probability)", fontsize=10)
    for t, mk in [(0.1, "o"), (0.5, "s"), (1.0, "^")]:
        l = -(sims[0] / t) + math.log(np.exp(sims / t).sum())
        a1.plot([t], [math.exp(-l)], mk, color=INK, ms=5)
        a2.plot([t], [l], mk, color=INK, ms=5)
    for a in (a1, a2):
        a.set_xlabel("temperature $\\tau$")
        a.set_xlim(0, 2.0)
        a.grid(True)
    a1.axhline(1 / 3, color=MUTED, lw=1, ls="--")
    a1.text(1.95, 1 / 3 + 0.03, "1/3: no preference", fontsize=8.5, ha="right", color=MUTED)
    save(fig, "ssl-temperature",
         "<b>The temperature in the worked InfoNCE example</b> (cosine similarities 0.9 to the positive, 0.1 and "
         "−0.2 to the negatives). A small τ makes the softmax sharp: the same similarities give a probability near 1 "
         "and a loss near 0. A large τ flattens it toward 1/3. Markers: τ = 0.1, 0.5, 1.",
         alt="Probability of the positive and InfoNCE loss as functions of the temperature", width=720)


if __name__ == "__main__":
    paradigms()
    pretrain_probe()
    triplet()
    temperature()
    print("wrote ssl-paradigms, ssl-pretrain-probe, ssl-triplet, ssl-temperature")
