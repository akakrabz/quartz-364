#!/usr/bin/env python3
"""Recompute every number on the unit 10 pages (Lecture 25, self-supervised learning). numpy only.

    python3 -B tools/verify_ssl.py          # ends with ALL OK

The PyTorch snippets on the pages cannot be run here (no torch); their index arithmetic is mirrored
in numpy below (np.rot90 with axes=(2, 3) is torch.rot90 with dims=(2, 3); np.repeat(np.arange(4), B)
is torch.arange(4).repeat_interleave(B)).
"""
import itertools
import math
import sys

import numpy as np

n_ok = 0
rng = np.random.default_rng(364025)


def ok(cond, what):
    global n_ok
    n_ok += 1
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        sys.exit(1)


def close(a, b, tol=1e-9):
    return np.allclose(a, b, atol=tol, rtol=0)


# ------------------------------------------------------------------ pretext tasks: jigsaw
ok(math.factorial(9) == 362_880, "jigsaw: 9 tiles have 9! = 362,880 orders")
ok(225 == 3 * 75 and 75 - 64 == 11, "jigsaw (paper): 225 x 225 crop = 3 x 3 cells of 75; a 64-px tile leaves 11 px of play")
gaps = [75 + o2 - (o1 + 64) for o1 in range(12) for o2 in range(12)]
ok(min(gaps) == 0 and max(gaps) == 22 and abs(np.mean(gaps) - 11) < 1e-12,
   "jigsaw (paper): gaps between neighbouring tiles run from 0 to 22 px, 11 px on average")
ok(round(1000 / math.factorial(9) * 100, 2) == 0.28, "jigsaw (paper): 1,000 permutations are 0.28% of all orders")
perm = [2, 0, 1]                                   # a toy 3-tile check of 'predict the shuffle'
tiles = np.array([10, 20, 30])
shuffled = tiles[perm]
ok(list(shuffled[np.argsort(perm)]) == [10, 20, 30] and list(shuffled) == [30, 10, 20],
   "jigsaw: knowing the permutation index undoes the shuffle")

# ------------------------------------------------------------------ pretext tasks: rotations
B, C, H = 3, 2, 5
x = rng.standard_normal((B, C, H, H))
xs = [np.rot90(x, k, axes=(2, 3)) for k in range(4)]
X = np.concatenate(xs)
y = np.repeat(np.arange(4), B)
ok(X.shape == (4 * B, C, H, H) and y.shape == (4 * B,), "rotation batch: (4B, C, H, W) images and (4B,) labels")
ok(list(y) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], "rotation batch: labels 0..3, each repeated B times")
ok(all(close(np.rot90(X[i], -y[i], axes=(1, 2)), x[i % B]) for i in range(4 * B)),
   "rotation batch: undoing label y[i] rotations recovers the original image")
ok(close(np.rot90(x, 4, axes=(2, 3)), x) and close(np.rot90(np.rot90(x, 1, axes=(2, 3)), 3, axes=(2, 3)), x),
   "four quarter turns are the identity")
r = np.rot90(np.zeros((1, 3, 4, 6)), 1, axes=(2, 3))
ok(r.shape == (1, 3, 6, 4), "a 90-degree turn swaps H and W: non-square images cannot be concatenated with the originals")
ok(close(np.rot90(x, 2, axes=(2, 3)), x[:, :, ::-1, ::-1]) and close(np.rot90(x, 1, axes=(2, 3)), np.swapaxes(x, 2, 3)[:, :, ::-1, :]),
   "rotations by 90/180/270 degrees are flips and transposes (no interpolation)")
abl = {"4 rotations": 89.06, "8 rotations": 88.51, "0 and 180": 87.46, "90 and 270": 85.52}
ok(max(abl, key=abl.get) == "4 rotations", "RotNet ablation (paper, CIFAR-10): four rotations score best")

# ------------------------------------------------------------------ pretext tasks: missing words
sentence = "I love dogs because they are cute, fun to play with, and so soft!"
words = [w.strip(",!") for w in sentence.split()]
ok(len(words) == 14, "the notebook's sentence has 14 words")
ok(len(words) == 14 and math.comb(14, 2) == 91 and math.comb(14, 3) == 364,
   "one deleted word: 14 puzzles; two: C(14,2) = 91; three: C(14,3) = 364")
ok(len(list(itertools.combinations(range(14), 2))) == 91, "C(14,2) by enumeration")
ok(14 - 1 == 13, "next-word prediction on a 14-token sequence gives 13 (prefix, next word) targets")

# ------------------------------------------------------------------ linear probe
for n_classes, n in [(10, 5_130), (200, 102_600)]:
    ok(512 * n_classes + n_classes == n, f"linear probe on 512 features, {n_classes} classes: {n:,} parameters")
ok(512 * 1000 + 1000 == 513_000, "ResNet-18's own ImageNet head: 513,000 parameters")

# ------------------------------------------------------------------ contrastive: triplet loss
a, p, n1, n2 = map(np.array, ([1, 1], [1, 2], [4, 5], [1, -0.5]))
d = lambda u, v: float(np.linalg.norm(u - v))
ok(d(a, p) == 1 and d(a, n1) == 5 and d(a, n2) == 1.5, "triplet example: d(a,p) = 1, d(a,n1) = 5, d(a,n2) = 1.5")
trip = lambda dp, dn, m: max(0.0, dp - dn + m)
ok(trip(d(a, p), d(a, n1), 1.0) == 0.0, "triplet loss with n1 (margin 1): max(0, 1 - 5 + 1) = 0")
ok(trip(d(a, p), d(a, n2), 1.0) == 0.5, "triplet loss with n2 (margin 1): max(0, 1 - 1.5 + 1) = 0.5")
ok(trip(d(a, p), d(a, n2), 0.0) == 0.0, "with margin 0 the n2 triplet would already count as solved")

# ------------------------------------------------------------------ contrastive: cosine similarity
u, v = np.array([1, 2, 2]), np.array([2, 1, 2])
cs = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
ok(u @ v == 8 and np.linalg.norm(u) == 3 and np.linalg.norm(v) == 3 and abs(cs - 8 / 9) < 1e-12 and round(cs, 3) == 0.889,
   "cosine similarity of (1,2,2) and (2,1,2): 8/9 = 0.889")
ok(abs(np.dot(u / 3, v / 3) - cs) < 1e-12, "after normalizing to unit length, a dot product is the cosine similarity")

# ------------------------------------------------------------------ contrastive: InfoNCE worked example
s = np.array([0.9, 0.1, -0.2])                       # positive first


def info_nce(s, tau):
    z = s / tau
    return float(-z[0] + np.log(np.exp(z).sum()))


for tau, loss, prob in [(0.5, 0.2721, 0.7618), (1.0, 0.5778, 0.5611), (0.1, 0.000352, 0.99965)]:
    L = info_nce(s, tau)
    ok(abs(L - loss) < 5e-5 if loss > 0.01 else abs(L - loss) < 5e-7, f"InfoNCE example, tau = {tau}: loss {L:.6f}")
    ok(abs(math.exp(-L) - prob) < 5e-5, f"InfoNCE example, tau = {tau}: probability of the positive {math.exp(-L):.5f}")
z = s / 0.5
ok(close(z, [1.8, 0.2, -0.4]) and abs(np.exp(z).sum() - 7.9414) < 5e-5 and abs(math.exp(1.8) - 6.0496) < 5e-5,
   "tau = 0.5: logits 1.8, 0.2, -0.4; e^1.8 = 6.0496; sum 7.9414")
ok(abs(info_nce(s, 1e3) - math.log(3)) < 1e-3, "very large tau: loss -> log 3 (probability 1/3)")
# it is cross-entropy with the positive as the correct class
logits = s / 0.5
ce = -np.log(np.exp(logits[0]) / np.exp(logits).sum())
ok(abs(ce - info_nce(s, 0.5)) < 1e-12, "InfoNCE = cross-entropy of logits s/tau with target 0 (the positive)")

# ------------------------------------------------------------------ SimCLR NT-Xent, mirrored from the page's code
N, D, tau = 5, 7, 0.5
z1, z2 = rng.standard_normal((N, D)), rng.standard_normal((N, D))
Z = np.concatenate([z1, z2])
Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
S = Z @ Z.T / tau
np.fill_diagonal(S, -np.inf)
target = np.concatenate([np.arange(N, 2 * N), np.arange(N)])
logsm = S - np.log(np.exp(S).sum(axis=1, keepdims=True))
loss_code = float(-logsm[np.arange(2 * N), target].mean())


def ell(i, j):                                       # the paper's l(i, j), views stacked as above
    num = math.exp(Z[i] @ Z[j] / tau)
    den = sum(math.exp(Z[i] @ Z[k] / tau) for k in range(2 * N) if k != i)
    return -math.log(num / den)


loss_paper = sum(ell(k, k + N) + ell(k + N, k) for k in range(N)) / (2 * N)
ok(abs(loss_code - loss_paper) < 1e-12, "NT-Xent: the page's cross-entropy code equals the paper's formula (1/2N) sum l(i,j) + l(j,i)")
ok(all(target[target[i]] == i for i in range(2 * N)), "NT-Xent: row i's positive is row target[i], and the pairing is symmetric")
ok(2 * N - 2 == 8, f"NT-Xent: with N = {N} images each anchor has 1 positive and 2(N-1) = 8 negatives")
ok(2 * 4096 - 2 == 8190, "SimCLR's default batch of 4,096 images: 8,190 negatives per anchor")

# ------------------------------------------------------------------ CLIP counts
ok(32768 ** 2 == 1_073_741_824 and 32768 ** 2 - 32768 == 1_073_709_056,
   "CLIP batch of 32,768 pairs: 32,768 correct and 1,073,709,056 wrong pairings per step")
Nc = 4
img, txt = rng.standard_normal((Nc, 3)), rng.standard_normal((Nc, 3))
img /= np.linalg.norm(img, axis=1, keepdims=True)
txt /= np.linalg.norm(txt, axis=1, keepdims=True)
Lg = img @ txt.T / 0.07
ce_rows = -np.mean([Lg[i, i] - np.log(np.exp(Lg[i]).sum()) for i in range(Nc)])
ce_cols = -np.mean([Lg[i, i] - np.log(np.exp(Lg[:, i]).sum()) for i in range(Nc)])
ok(Lg.shape == (Nc, Nc) and np.isfinite(ce_rows) and np.isfinite(ce_cols),
   "CLIP: an N x N similarity matrix; cross-entropy along rows (image -> text) and columns (text -> image)")
ok(abs(1 / 0.07 - 14.2857) < 1e-4, "CLIP's initial temperature 0.07 multiplies the logits by about 14.3")

print(f"\nALL OK ({n_ok} checks)")
