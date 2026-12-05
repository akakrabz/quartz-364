---
title: "Self-supervised learning"
description: "Unit 10 (Lecture 25, after Midterm 2): learning from unlabelled data with pretext tasks (jigsaw puzzles, image rotations, missing and next words), reusing the pre-trained backbone with a task-specific head or a linear probe, foundation models, and contrastive learning with the triplet and InfoNCE losses, SimCLR, CLIP and DINO."
tags: [unit, self-supervised]
aliases: ["unit 10", "Lecture 25"]
---

*Lecture 25 · after [[9-midterm-2/index|Midterm 2]] (Lecture 24 was the exam) · builds on [[5-deep-networks/index|Deep networks]] and [[7-transformers/index|Transformers]]*

The whole course so far has trained models on labelled data: every image had its class, every sentence its translation. Lecture 25 ("Self-supervised Learning") asks how to learn from data that nobody labelled. The answer is a **pretext task**: change the data in a way the program knows (shuffle an image's tiles, rotate it, delete a word) and train the model to recognise the change. The labels are free and exact, so the model can learn from as much data as exists. The point is not the pretext task itself but the **backbone** it trains, which is then reused with a small **task-specific head**, or tested with a **linear probe**, on the task you actually care about. The lecture ends with **contrastive learning**, where the pretext task is to tell which of three images is an augmented copy of which.

1. [[10-self-supervised-learning/self-supervised-learning|Self-supervised learning]] — supervised vs unsupervised vs self-supervised, pretext task and supervisory signal, why it pays off when data is cheap and labels are not, and the two-stage recipe.
2. [[10-self-supervised-learning/pretext-tasks|Pretext tasks]] — jigsaw puzzles ($9! = 362{,}880$ orders; the paper uses 1,000), rotations by multiples of $90°$, missing and next words; a rotation batch in PyTorch; the lecture exercise on inventing pretext tasks; what makes a good one.
3. [[10-self-supervised-learning/pretraining-and-linear-probes|Pre-training, backbones and linear probes]] — the backbone as feature extractor, the linear probe as logistic regression on frozen features ($d\cdot C + C$ parameters), freezing vs fine-tuning, which layer to use, foundation models.
4. [[10-self-supervised-learning/contrastive-learning|Contrastive learning]] — anchor, positive and negative; the triplet loss with a margin; InfoNCE / NT-Xent as cross-entropy over cosine similarities with a temperature; SimCLR, CLIP and DINO.

> [!note] Sources for this unit
> The Lecture 25 notebook (`py-complete/Lecture25/L25_Self_Supervised_Learning.ipynb`) is text only: no code was run in it, and it shows three figures, two from the papers it cites and one from V7 Labs' guide to contrastive learning. No recording of Lecture 25 was in the course's `transcript/` folder when these pages were written (Dec 5, 2026), so they have no **From the lecture** sections. Details marked "from the paper" (jigsaw geometry and permutation count, the rotation ablation, the losses, SimCLR, CLIP and DINO facts) come from the papers the notebook links. The PyTorch snippets are this site's, built from APIs of earlier lectures; their indexing and every number on these pages are rechecked by `tools/verify_ssl.py`.

**Lecture 25 at a glance.** Goals from the notebook: explain how self-supervised learning relates to supervised and unsupervised learning; describe pretext tasks and give examples; understand how self-supervision pre-trains general-purpose feature extractors or foundation models and how to build task-specific heads on them; explain how contrastive learning is used for pre-training. One in-class exercise: invent pretext tasks for traffic video from 50 cameras, audio of 20 speakers saying the numbers 0 to 12, and pairs of sentences.

Related: [[1-foundations/what-is-machine-learning|What is machine learning]] · [[5-deep-networks/data-augmentation|Data augmentation]] · [[7-transformers/vision-transformer|Vision Transformer]] · [[lectures|Lectures → topics]]
