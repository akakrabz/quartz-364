---
title: "Pretext tasks: jigsaw puzzles, rotations, missing words"
description: "The pretext tasks of Lecture 25: solving 3×3 jigsaw puzzles of image tiles (Noroozi and Favaro), predicting which of four 90° rotations was applied (Gidaris et al.), and filling in missing or next words in text, with the details from the papers that make each task work, a rotation batch in PyTorch, the lecture exercise on inventing pretext tasks, and what makes a pretext task good."
tags: [topic, self-supervised]
aliases: ["pretext task", "pre-text task", "jigsaw puzzle task", "rotation prediction", "RotNet", "context-free network", "masked word prediction", "next word prediction"]
---

*Lecture 25 · [[10-self-supervised-learning/index|Self-supervised learning]] · builds on [[10-self-supervised-learning/self-supervised-learning|self-supervised learning]] · uses [[3-linear-models/multiclass-logistic-regression|multi-class classification]] and [[5-deep-networks/convolutional-layers|CNNs]]*

> [!abstract] In one breath
> A pretext task takes unlabelled data, changes it in a way the program knows, and trains a model to say what was changed. **Jigsaw:** cut an image into 9 tiles, shuffle them, predict the shuffle. **Rotation:** rotate an image by 0°, 90°, 180° or 270°, predict which. **Missing words:** delete a word, predict it. Each is ordinary classification with free labels; each can only be solved by noticing what is in the data (where a tiger's head goes, which way a bird's beak points, what a sentence means).

## What it is

Every pretext task in Lecture 25 has the same three parts:

1. a **transformation** applied to an unlabelled example: shuffle tiles, rotate, delete a word;
2. a **label** that records the transformation: the shuffle order, the rotation index, the deleted word;
3. a model trained to predict the label from the transformed example, with an ordinary [[3-linear-models/multiclass-logistic-regression|cross-entropy loss]].

The program applied the transformation, so the label is exact and costs nothing. The task is chosen so that the model cannot solve it without learning what the data looks like.

## What you should know

- **Jigsaw** (Noroozi and Favaro): $3\times3$ tiles, so $9! = 362{,}880$ possible orders. The paper uses a fixed set of 1,000 permutations and treats the task as 1,000-way classification. Tiles get **random gaps (jitter)** so that matching edge pixels is not a shortcut.
- **Rotation** (Gidaris et al., RotNet): rotations by $0°, 90°, 180°, 270°$, a 4-way classification. To say which way is up, the model must find the object's parts (eyes, beak, wings).
- **Missing or next word:** delete a word and predict it, or predict the next word from the ones before. One sentence gives many puzzles. This is how large language models are pre-trained.
- A good pretext task is cheap to label, needs the features you want, and has no **shortcut**: a low-level cue that solves the task without understanding the content.
- Pretext tasks exist for any kind of data: video, audio, pairs of sentences (the [[#lecture-exercise-invent-a-pretext-task|lecture exercise]]).

## Jigsaw puzzles

One of the earliest self-supervised methods: *Unsupervised Learning of Visual Representations by Solving Jigsaw Puzzles* (Noroozi and Favaro, [arXiv:1603.09246](https://arxiv.org/abs/1603.09246); the arXiv version is from March 2016, and the notebook dates it 2017). The lecture shows the paper's figure:

![[l25-jigsaw.jpg|The jigsaw pretext task (figure from Noroozi and Favaro, shown in Lecture 25): (a) a 3×3 grid of tiles, slightly offset from one another, is cut from the image; (b) the tiles shuffled; (c) the solved puzzle]]

The task: take an image (or a large region of one), cut it into 9 non-overlapping tiles, shuffle them, and train the model to predict the shuffle order.

- **Why jitter.** In panel (a) the tiles do not touch. The notebook: the small random shifts stop the model from "learning to match adjacent pixel values as a shortcut"; it has to use what is in the tiles (a head goes above a body) to solve the puzzle.
- **Why not all $9!$ orders.** $9! = 362{,}880$ classes is far too many. The notebook: "curating a smaller set of possible permutations is effective and much more tractable."

> [!note] From the paper (not in the notebook)
> - **Geometry.** A random $225\times225$ crop is split into a $3\times3$ grid of $75\times75$ cells, and a $64\times64$ tile is taken from each cell at a random position. Neighbouring tiles are therefore 0 to 22 pixels apart, 11 on average.
> - **Permutations.** The default set has 1,000 permutations (0.28% of all orders), picked greedily so that they differ from each other as much as possible (average Hamming distance 8). The network predicts which of the 1,000 was used.
> - **Network.** Each tile goes through the same AlexNet-style stack of layers (shared weights, a "context-free network"); the nine tile features are concatenated and classified.
> - **Other shortcuts blocked.** Each tile's mean and standard deviation are normalized separately, some training images are grayscale, and colour channels are jittered, all so that low-level colour and lens artefacts cannot reveal a tile's position.
> - **Task difficulty.** Too few or too similar permutations made the features worse; the authors conclude that a good pretext task is "neither simple nor ambiguous".

## Image rotations

*Unsupervised Representation Learning by Predicting Image Rotations* (Gidaris, Singh and Komodakis, ICLR 2018; [arXiv:1803.07728](https://arxiv.org/abs/1803.07728)) uses about the simplest pretext task there is: rotate each image by a multiple of $90°$ and predict which one.

![[l25-rotations.png|The rotation pretext task (figure from Gidaris et al., shown in Lecture 25): one image X is rotated by 0°, 90°, 180° and 270° (labels y = 0, 1, 2, 3), the same ConvNet F sees each copy, and the objective is to maximize the probability of the correct rotation]]

Four copies of each image, four classes, one shared CNN, cross-entropy. The notebook's argument for why this teaches anything: to say which way the bird is rotated, you look for its eyes and beak or the position of its wings. A model that solves the task has learned to find those parts, and they are "underlying concepts in the dataset that would be useful in some future task".

> [!note] From the paper (not in the notebook)
> - **Why four rotations.** Multiples of $90°$ need no interpolation (they are flips and transposes), so there are no resampling artefacts to give the rotation away. Photos are normally taken upright, so "which way is up" usually has one answer.
> - **The ablation** (CIFAR-10, features from block 2 of a 4-block network, accuracy of a classifier trained on them): 4 rotations 89.06%, 8 rotations (multiples of $45°$) 88.51%, only $0°$ and $180°$ 87.46%, only $90°$ and $270°$ 85.52%. Two classes are too easy; with eight, some rotations are hard to tell apart.
> - **Which layer.** The best features came from the second block, not the last: later blocks specialize in the rotation task itself. See [[10-self-supervised-learning/pretraining-and-linear-probes#freezing-or-fine-tuning|freezing or fine-tuning]].

### A rotation batch in PyTorch

The notebook has no code; this sketch uses only APIs from earlier lectures. It turns a batch of $B$ unlabelled images into $4B$ labelled ones.

```python
def rotation_batch(x):                     # x: (B, C, H, W), H == W
    xs = [torch.rot90(x, k, dims=(2, 3)) for k in range(4)]
    y = torch.arange(4).repeat_interleave(x.size(0))
    return torch.cat(xs), y                # (4B, C, H, W), (4B,)
```

- [`torch.rot90`](https://docs.pytorch.org/docs/stable/generated/torch.rot90.html) turns the image $k$ quarter turns in the plane of the last two dimensions.
- `torch.cat` stacks all $k=0$ copies, then all $k=1$ copies, and so on; [`repeat_interleave`](https://docs.pytorch.org/docs/stable/generated/torch.repeat_interleave.html) builds labels in the same order. For $B = 3$: `y = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]`.
- The images must be square: a quarter turn swaps $H$ and $W$, and `torch.cat` needs equal shapes. Crop to a square first.
- The model is any image classifier with 4 outputs, trained with [`nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) on `(images, y)` in the usual [[4-pytorch-training/training-loop|training loop]].

## Missing and next words

Self-supervision started in computer vision, but one of its biggest successes is in text. The notebook's sentence:

``"I love dogs because they are cute, fun to play with, and so soft!"``

Delete one word and ask the model to fill it in:

``"I love dogs <WORD> they are cute, fun to play with, and so soft!"``

``"I love dogs because they are cute, <WORD> to play with, and so soft!"``

To choose the missing word, the model needs some understanding of the sentence. The task scales in two ways:

- **More puzzles per sentence.** The sentence has 14 words, so deleting one word gives 14 puzzles, deleting two gives $\binom{14}{2} = 91$, and removing more words makes each puzzle harder.
- **More text.** Nobody labels anything, so the task runs on any text that can be collected and cleaned, up to "the entire internet" (notebook).

**Next-word prediction** is the same idea with the deleted word always at the end of what the model sees. A sequence of $T$ tokens gives $T-1$ training targets at once (predict token 2 from token 1, token 3 from tokens 1–2, …). A Transformer decoder does exactly this in one pass using the [[7-transformers/attention#masked-self-attention|causal mask]], which is how large language models are pre-trained. The notebook asks you to predict the missing word "either with no prompting or from a short-list of options": a classification over the whole vocabulary or over a few candidates.

## Lecture exercise: invent a pretext task

The notebook asks for pretext tasks on three data sources. It gives no answers; the ones below are this site's suggestions. A good answer names the transformation, the label, and what the model must understand to predict it.

1. Video of vehicle traffic from 50 cameras in a city.
2. Audio of 20 speakers saying the numbers 0 to 12.
3. Text made of pairs of sentences.

> [!solution]- Possible answers (this site's, not from the notebook)
> 1. **Traffic video.** Shuffle a few frames of a clip and predict their order (requires understanding motion). Play a clip forwards or backwards and predict which (cars do not drive in reverse at speed). Mask a frame and predict it from its neighbours. Predict which of the 50 cameras a frame came from (the camera index is recorded automatically, so no one labels it). Rotations and jigsaw puzzles also work on single frames.
> 2. **Speech audio.** Hide a short stretch of the recording and predict it from the rest. Speed the clip up or slow it down and predict the factor. Reverse it and predict whether it was reversed. Cut two crops from the same recording and from different recordings and ask which pair matches (a contrastive task, see [[10-self-supervised-learning/contrastive-learning|contrastive learning]]).
> 3. **Sentence pairs.** Swap the two sentences in half of the pairs and predict whether they are in their original order. Replace the second sentence by a random one in half of the pairs and predict whether it is the real partner. Delete words and predict them, as above. (BERT, Devlin et al., was pre-trained on exactly two of these: masked words and "does sentence B follow sentence A?")

## What makes a good pretext task

From the lecture's examples and the two papers:

- **Free, exact labels.** The program that changed the data knows the answer.
- **Needs the right features.** Rotation needs object parts; jigsaw needs the layout of objects; missing words need meaning. If a task can be solved without the features you want later, it teaches nothing useful.
- **No shortcuts.** Jigsaw tiles get gaps and per-tile normalization; rotations are limited to multiples of $90°$ so that resampling leaves no trace. Neural networks find low-level cues quickly, so the designer must remove them.
- **Neither too easy nor ambiguous.** Two rotations or a handful of jigsaw permutations are too easy; $45°$ rotations or near-identical permutations are ambiguous.

> [!trap] Common mistakes
> - **Thinking the pretext accuracy is the goal.** It is a means. A model that reaches 100% on the pretext task through a shortcut has learned nothing you can reuse.
> - **Predicting all $9!$ jigsaw orders.** 362,880 classes is impractical; the paper uses a curated set of 1,000.
> - **Rotating non-square images and concatenating.** A $90°$ turn swaps height and width.
> - **Calling next-word prediction supervised.** The "label" is the next word of the text itself, so no annotation was needed.

## PyTorch docs

- [`torch.rot90`](https://docs.pytorch.org/docs/stable/generated/torch.rot90.html) — rotate by multiples of $90°$ in a chosen plane, without interpolation.
- [`torch.repeat_interleave`](https://docs.pytorch.org/docs/stable/generated/torch.repeat_interleave.html) — build the rotation labels in the same order as the images.
- [`torch.cat`](https://docs.pytorch.org/docs/stable/generated/torch.cat.html) — stack the four rotated copies into one batch.
- [`torch.randperm`](https://docs.pytorch.org/docs/stable/generated/torch.randperm.html) — a random shuffle, e.g. of jigsaw tiles or video frames.
- [`torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) — every pretext task here is classification.
- [`torchvision.transforms`](https://docs.pytorch.org/vision/stable/transforms.html) — crops and other image transformations.

Related: [[10-self-supervised-learning/self-supervised-learning|Self-supervised learning]] · [[10-self-supervised-learning/pretraining-and-linear-probes|Pre-training and linear probes]] · [[10-self-supervised-learning/contrastive-learning|Contrastive learning]] · [[7-transformers/attention|Attention]] · [[5-deep-networks/data-augmentation|Data augmentation]]
