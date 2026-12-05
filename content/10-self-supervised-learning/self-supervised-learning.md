---
title: "Self-supervised learning"
description: "What self-supervised learning is (Lecture 25): a pretext task computes training targets from unlabelled data, so a model is trained with the tools of supervised learning but without annotation. How it relates to supervised and unsupervised learning, why it pays off when data is cheap and labels are not, and the two-stage recipe of pre-training and a task-specific head."
tags: [topic, self-supervised]
aliases: ["self-supervision", "SSL", "supervisory signal", "learning without labels"]
---

*Lecture 25 · [[10-self-supervised-learning/index|Self-supervised learning]] · builds on [[1-foundations/what-is-machine-learning#supervised-vs-unsupervised|supervised vs unsupervised learning]] · next: [[10-self-supervised-learning/pretext-tasks|pretext tasks]]*

> [!abstract] In one breath
> Supervised learning needs a target $y_i$ for every input $x_i$, and someone has to make those targets. **Self-supervised learning** makes them automatically: it changes the data in a known way (rotate an image, shuffle its tiles, delete a word) and asks the model to recognise or undo the change. That **pretext task** has free, exact labels, so it can use as much data as exists. Solving it forces the model to learn useful features, which are then reused for the task you actually care about.

## What it is

Lecture 1 split machine learning into two kinds ([[1-foundations/what-is-machine-learning#supervised-vs-unsupervised|supervised vs unsupervised]]). In supervised learning every example comes with a ground-truth target; in unsupervised learning there is input data and nothing else. The course has mostly done supervised learning: regression, classification, segmentation, translation.

Self-supervised learning sits between the two. The Lecture 25 notebook defines it through two terms:

> [!definition] Pretext task and supervisory signal
> A **pretext task** (the notebook writes "pre-text") is a task defined on the available data whose ground-truth labels are created by simple manipulations of the data itself. Solving it requires the model to understand the input and its features; the labels it produces are the **supervisory signal**. The notebook's picture: the model is "playing a game or solving a puzzle".

<!-- fig:ssl-paradigms -->
<figure class="cs-fig"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 250" width="760" height="250" role="img" style="font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;font-size:13px"><title>Supervised, unsupervised and self-supervised learning compared</title><defs><marker id="ARR" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs><text x="130" y="20" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:15px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;font-weight:600;">supervised</text><text x="130" y="40" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:12px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">you have x and y</text><text x="380" y="20" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:15px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;font-weight:600;">unsupervised</text><text x="380" y="40" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:12px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">you have x only</text><text x="630" y="20" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:15px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;font-weight:600;">self-supervised</text><text x="630" y="40" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:12px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">you have x only; y is computed from x</text><rect x="28" y="79" width="84" height="42" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="70" y="100" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">image x</text><rect x="135" y="79" width="110" height="42" rx="6" fill="var(--accent)" fill-opacity="0.14" stroke="var(--accent)" stroke-width="1.4"/><text x="190" y="92" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">label y</text><text x="190" y="109" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">typed in by a person</text><rect x="45" y="174" width="170" height="42" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="130" y="195" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">model learns x → y</text><line x1="75" y1="121" x2="112" y2="174" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M112.0,174.0 L105.1,170.3 L110.9,166.3 Z" fill="currentColor"/><line x1="185" y1="121" x2="148" y2="174" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M148.0,174.0 L149.1,166.3 L154.9,170.3 Z" fill="currentColor"/><rect x="338" y="79" width="84" height="42" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="380" y="100" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">image x</text><rect x="285" y="174" width="190" height="42" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="380" y="187" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">model finds structure</text><text x="380" y="204" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">clusters, new samples</text><line x1="380" y1="121" x2="380" y2="174" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M380.0,174.0 L376.5,167.0 L383.5,167.0 Z" fill="currentColor"/><rect x="518" y="79" width="84" height="42" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="560" y="100" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">image x</text><rect x="625" y="79" width="130" height="42" rx="6" fill="var(--hi)" fill-opacity="0.14" stroke="var(--hi)" stroke-width="1.4"/><text x="690" y="92" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">rotate x by 90°</text><text x="690" y="109" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">pretext label y = 1</text><line x1="602" y1="100" x2="625" y2="100" stroke="var(--hi)" stroke-width="1.5" stroke-linecap="round"/><path d="M625.0,100.0 L618.0,103.5 L618.0,96.5 Z" fill="var(--hi)"/><rect x="537" y="174" width="190" height="42" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="632" y="187" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">model learns x′ → y</text><text x="632" y="204" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">with supervised tools</text><line x1="690" y1="121" x2="652" y2="174" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M652.0,174.0 L653.2,166.3 L658.9,170.4 Z" fill="currentColor"/><line x1="255" y1="60" x2="255" y2="230" stroke="var(--muted)" stroke-width="1" stroke-linecap="round" stroke-dasharray="3 4"/><line x1="505" y1="60" x2="505" y2="230" stroke="var(--muted)" stroke-width="1" stroke-linecap="round" stroke-dasharray="3 4"/></svg><figcaption><b>Where self-supervised learning sits.</b> Like unsupervised learning it needs no annotation; like supervised learning it trains on (input, target) pairs, because a <i>pretext task</i> computes the target from the input itself (here: which rotation was applied).</figcaption></figure>

Strictly speaking, self-supervised learning is a kind of **unsupervised** learning: no human annotated anything, and the model "discovers its own supervisory cues" (notebook). In practice it is trained exactly like a supervised model, with the same losses, optimizers and training loop, because every example does have a target. The target just was not typed in by a person.

## What you should know

- **Supervised:** inputs and annotated targets. **Unsupervised:** inputs only. **Self-supervised:** inputs only, plus targets *computed* from the inputs by a pretext task.
- Self-supervision counts as unsupervised learning (no annotation), but uses supervised machinery (a loss on (input, target) pairs).
- A **pretext task** manipulates the data in a known way and asks the model to recognise or undo the manipulation. Examples from the lecture: [[10-self-supervised-learning/pretext-tasks#jigsaw-puzzles|jigsaw puzzles]], [[10-self-supervised-learning/pretext-tasks#image-rotations|image rotations]], [[10-self-supervised-learning/pretext-tasks#missing-and-next-words|missing or next words]].
- Nobody cares about the pretext task's answers. Its purpose is to make the model learn features that are useful for something else.
- **Why:** data is abundant, good annotation is expensive. Self-supervision scales to data nobody has labelled, such as the whole internet for language models.
- **How:** pre-train a **backbone** on the pretext task, then reuse it with a small **task-specific head** on a labelled data set ([[10-self-supervised-learning/pretraining-and-linear-probes|pre-training and linear probes]]). The simplest head is a **linear probe**.
- **Contrastive learning** is the self-supervised family that has mattered most since about 2020 ([[10-self-supervised-learning/contrastive-learning|contrastive learning]]).
- Large self-supervised models that serve many downstream tasks are called **foundation models**.

## Three kinds of learning side by side

| | supervised | unsupervised | self-supervised |
| --- | --- | --- | --- |
| data | $(x_i, y_i)$ pairs | $x_i$ only | $x_i$ only |
| where the target comes from | a person annotated it | there is none | computed from $x_i$ by a pretext task |
| what the model learns | the mapping $x \to y$ | structure: groups, a data distribution | features that solve the pretext task |
| course examples | [[3-linear-models/logistic-regression\|logistic regression]], [[5-deep-networks/semantic-segmentation\|segmentation]], [[7-transformers/sequence-to-sequence-rnns\|translation]] | clustering, image generation ([[8-diffusion-models/index\|diffusion models]]) | Lecture 25: rotations, jigsaw puzzles, missing words, contrastive learning |
| cost of more data | grows with annotation effort | low | low: only cleaning and formatting |

> [!example] Which kind of learning is it?
> 1. A photo collection where every photo has been tagged with the species shown. Train a classifier.
> 2. The same photos without tags. Each photo is cut into nine tiles, the tiles are shuffled, and a model predicts how they were shuffled.
> 3. The same photos without tags. Group them into an unknown number of piles of similar photos.
> 4. A large pile of web text. Delete one word from every sentence and train a model to fill it in.

> [!solution]- Answers
> 1. **Supervised:** the targets were annotated by people.
> 2. **Self-supervised:** the target (the shuffle order) is computed by the program that did the shuffling. This is the [[10-self-supervised-learning/pretext-tasks#jigsaw-puzzles|jigsaw pretext task]].
> 3. **Unsupervised (clustering):** there is no target at all, computed or annotated.
> 4. **Self-supervised:** the deleted word is the target, and nobody had to label anything. This is how language models are trained.

## Why bother: data is cheap, labels are not

The notebook's answer to "why" is one observation: "Today, data is abundant while high-quality annotations can be quite expensive, especially for more complex tasks." A per-pixel [[5-deep-networks/semantic-segmentation|segmentation mask]] takes far longer to draw than a single class label, and medical or scientific labels need experts. Unlabelled images, video, audio and text, on the other hand, keep piling up.

A pretext task turns that pile into training data with no human in the loop. The model it trains has learned something "semantically significant to representing the data" (notebook), even though the pretext answers themselves are useless. The payoff comes afterwards, when that model is reused:

- as a **feature extractor** with a small head trained on a small labelled set (a linear probe, for example), or
- as the **foundation** for many different supervised tasks on the same kind of data.

Language models are the clearest case. Predicting a missing or the next word needs no annotation, so it can be applied to "massive corpus of data, e.g. the entire internet" (notebook). The only human effort left is cleaning and formatting the text.

## The recipe in two stages

1. **Pre-training.** Choose a pretext task on the unlabelled data. Train a **backbone** network plus a small pretext head on it, for as long as the data allows.
2. **Downstream.** Throw the pretext head away. Attach a **task-specific head** to the backbone and train on the (usually much smaller) labelled data set for the real task. With a frozen backbone and a single linear layer as head, this is a **linear probe**.

Both stages, the freezing and the code: [[10-self-supervised-learning/pretraining-and-linear-probes|pre-training, backbones and linear probes]].

> [!trap] Common mistakes
> - **"Self-supervised means some data is labelled."** No: that is *semi-supervised* learning. Self-supervised learning uses no annotation at all; its targets are computed.
> - **Judging the model by its pretext accuracy.** A model can solve the pretext task well through a shortcut and learn nothing useful (see [[10-self-supervised-learning/pretext-tasks#what-makes-a-good-pretext-task|what makes a good pretext task]]). What counts is how good the features are on the downstream task.
> - **Calling it "supervised" because it has a loss and targets.** The mechanics are supervised; the data is not. The notebook files self-supervision under unsupervised learning.

## PyTorch docs

The Lecture 25 notebook has no code. Self-supervised pre-training uses the same building blocks as everything since Lecture 10:

- [`torch.nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) — backbones and heads are ordinary modules.
- [`torchvision.models`](https://docs.pytorch.org/vision/stable/models.html) — ready-made backbones and pretrained weights.
- [Transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — reusing a pretrained network with a new head, the downstream half of the recipe.

Related: [[1-foundations/what-is-machine-learning|What is machine learning]] · [[10-self-supervised-learning/pretext-tasks|Pretext tasks]] · [[10-self-supervised-learning/pretraining-and-linear-probes|Pre-training and linear probes]] · [[10-self-supervised-learning/contrastive-learning|Contrastive learning]]
