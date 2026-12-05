---
title: "Pre-training, backbones and linear probes"
description: "How a self-supervised model is used (Lecture 25): a backbone pre-trained on a pretext task becomes a feature extractor, a task-specific head is trained on top, and the simplest head, a linear probe, is multi-class logistic regression on frozen features. Freezing against fine-tuning, which layer's features to use, parameter counts, PyTorch code, and foundation models."
tags: [topic, self-supervised]
aliases: ["linear probe", "linear probing", "backbone", "task-specific head", "feature extractor", "pre-training", "pretraining", "fine-tuning", "foundation model", "foundation models", "downstream task"]
---

*Lecture 25 · [[10-self-supervised-learning/index|Self-supervised learning]] · builds on [[10-self-supervised-learning/pretext-tasks|pretext tasks]] and [[3-linear-models/multiclass-logistic-regression|multi-class logistic regression]] · compare [[5-deep-networks/residual-connections#residual-networks-in-practice|pretrained ResNets]]*

> [!abstract] In one breath
> After pre-training on a pretext task, keep the network's **backbone** (everything up to the features) and drop its pretext head. For the task you care about, put a small **task-specific head** on the backbone and train it on your labelled data. The simplest head is one linear layer on a **frozen** backbone, a **linear probe**: multi-class logistic regression on learned features. If a linear probe does well, the backbone learned features that separate the classes.

## What it is

Lecture 25 answers "how and why do we use self-supervision?" in one word: **pre-training**. A pretext task lets a large model learn from data nobody labelled. That model is not useful by itself (nobody needs to know an image's rotation), but its inner layers now compute features that are "semantically significant to representing the data" (notebook).

> [!definition] Backbone, head, linear probe, foundation model
> - **Backbone:** the part of a model that turns raw input into a feature vector. In a CNN, the convolutional layers.
> - **Task-specific head:** a small network on top of the backbone that maps features to the output of one particular task (species, count, speed, …).
> - **Linear probe:** a head that is a single fully connected layer, trained on top of a backbone that is not updated. With a softmax and cross-entropy it is [[3-linear-models/multiclass-logistic-regression|multi-class logistic regression]] on the backbone's features.
> - **Foundation model:** a large model pre-trained (usually by self-supervision) on a broad data source, whose features serve as the starting point for many different downstream tasks.

<!-- fig:ssl-pretrain-probe -->
<figure class="cs-fig"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 300" width="760" height="300" role="img" style="font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;font-size:13px"><title>Two-stage diagram: pretext pre-training of a backbone, then a linear probe on the frozen backbone</title><defs><marker id="ARR" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs><text x="20" y="22" text-anchor="start" dominant-baseline="central" fill="currentColor" style="font-size:14px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;font-weight:600;">1 · pre-training on a pretext task (lots of unlabelled data)</text><rect x="20" y="55" width="130" height="40" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="85" y="67" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">unlabelled images</text><text x="85" y="84" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">millions, no labels</text><rect x="185" y="55" width="120" height="40" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="245" y="67" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">rotate by k·90°</text><text x="245" y="84" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">label = k</text><rect x="345" y="52" width="150" height="46" rx="6" fill="var(--accent)" fill-opacity="0.14" stroke="var(--accent)" stroke-width="1.4"/><text x="420" y="67" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">backbone</text><text x="420" y="84" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">conv layers</text><rect x="530" y="55" width="100" height="40" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="580" y="67" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">pretext head</text><text x="580" y="84" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">4 outputs</text><rect x="660" y="55" width="80" height="40" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="700" y="67" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">loss</text><text x="700" y="84" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">k = ?</text><line x1="150" y1="75" x2="185" y2="75" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M185.0,75.0 L178.0,78.5 L178.0,71.5 Z" fill="currentColor"/><line x1="305" y1="75" x2="345" y2="75" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M345.0,75.0 L338.0,78.5 L338.0,71.5 Z" fill="currentColor"/><line x1="495" y1="75" x2="530" y2="75" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M530.0,75.0 L523.0,78.5 L523.0,71.5 Z" fill="currentColor"/><line x1="630" y1="75" x2="660" y2="75" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M660.0,75.0 L653.0,78.5 L653.0,71.5 Z" fill="currentColor"/><text x="20" y="160" text-anchor="start" dominant-baseline="central" fill="currentColor" style="font-size:14px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;font-weight:600;">2 · downstream task (a small labelled data set)</text><rect x="20" y="195" width="130" height="40" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="85" y="207" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">labelled images</text><text x="85" y="224" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">e.g. bird species</text><rect x="345" y="192" width="150" height="46" rx="6" fill="var(--accent)" fill-opacity="0.14" stroke="var(--accent)" stroke-width="1.4" stroke-dasharray="5 4"/><text x="420" y="207" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">same backbone</text><text x="420" y="224" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">frozen: no updates</text><rect x="530" y="195" width="100" height="40" rx="6" fill="var(--hi)" fill-opacity="0.14" stroke="var(--hi)" stroke-width="1.4"/><text x="580" y="207" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">linear probe</text><text x="580" y="224" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">one nn.Linear</text><rect x="660" y="195" width="80" height="40" rx="6" fill="var(--paper)" stroke="currentColor" stroke-width="1.4"/><text x="700" y="207" text-anchor="middle" dominant-baseline="central" fill="currentColor" style="font-size:13px;font-family:inherit;">loss</text><text x="700" y="224" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:10.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">species?</text><line x1="150" y1="215" x2="345" y2="215" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M345.0,215.0 L338.0,218.5 L338.0,211.5 Z" fill="currentColor"/><line x1="495" y1="215" x2="530" y2="215" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M530.0,215.0 L523.0,218.5 L523.0,211.5 Z" fill="currentColor"/><line x1="630" y1="215" x2="660" y2="215" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M660.0,215.0 L653.0,218.5 L653.0,211.5 Z" fill="currentColor"/><line x1="420" y1="98" x2="420" y2="192" stroke="var(--accent)" stroke-width="1.5" stroke-linecap="round" stroke-dasharray="4 4"/><path d="M420.0,192.0 L416.5,185.0 L423.5,185.0 Z" fill="var(--accent)"/><text x="428" y="145" text-anchor="start" dominant-baseline="central" fill="var(--accent)" style="font-size:12px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">copy the trained weights</text><text x="580" y="113" text-anchor="middle" dominant-baseline="central" fill="var(--muted)" style="font-size:11.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">thrown away</text><text x="580" y="262" text-anchor="middle" dominant-baseline="central" fill="var(--hi)" style="font-size:11.5px;font-family:'Source Sans 3','Source Sans Pro',system-ui,sans-serif;">only these weights train</text></svg><figcaption><b>How self-supervision is used.</b> Stage 1 trains a backbone on a pretext task where labels cost nothing. Stage 2 keeps the backbone, drops the pretext head, and fits a small task-specific head on the backbone's features: with one linear layer this is a <i>linear probe</i>, i.e. multi-class logistic regression on learned features. Fine-tuning would also let the backbone change in stage 2.</figcaption></figure>

The notebook's example: take the convolutional layers of a CNN trained to predict [[10-self-supervised-learning/pretext-tasks#image-rotations|image rotations]], attach a fully connected layer, and train only that layer to classify bird species. "Thus, we only need to effectively fit a multiclass logistic regression model on top of a self-supervised model!"

## What you should know

- A self-supervised model is a **means**: its backbone is reused, its pretext head is thrown away.
- **Linear probe** = frozen backbone + one `nn.Linear` trained with cross-entropy = multi-class logistic regression on features $h = f(x)$.
- A linear probe has very few parameters: $d\cdot C + C$ for $d$ features and $C$ classes. ResNet-18 features ($d = 512$) and 10 classes: $5{,}130$ parameters.
- **Linear-probe accuracy** is the standard way to measure how good self-supervised features are: a single linear layer can only succeed if the classes are already separated in feature space.
- **Freezing** (only the head trains) needs little labelled data and compute. **Fine-tuning** (the backbone trains too, usually with a smaller learning rate) can adapt the features but needs more data and can overfit.
- The best features are not always at the last layer: the RotNet paper found its best features in an early block, and SimCLR discards its projection head.
- **Foundation models:** one self-supervised backbone, many heads (the notebook's traffic-camera example: vehicle detection, pedestrian counting, speed estimation, weather prediction).

## The linear probe

Write the backbone as a function $f$ with frozen parameters and the probe as a weight matrix $W \in \mathbb{R}^{C\times d}$ and bias $b\in\mathbb{R}^C$:

$$
h = f(x) \in \mathbb{R}^d, \qquad \hat{p} = \operatorname{softmax}(W h + b), \qquad \mathcal{L} = -\log \hat{p}_{y}.
$$

Only $W$ and $b$ are learned. With $h$ fixed, this is exactly the model of [[3-linear-models/multiclass-logistic-regression|multi-class logistic regression]], with the backbone's features in place of the raw inputs. Its decision regions are bounded by hyperplanes in feature space, so a linear probe scores well only when the backbone has already arranged the classes so that hyperplanes can separate them. That is why self-supervised papers report linear-probe accuracy: it measures the features, not the head.

| | parameters trained | for $d = 512$ |
| --- | --- | --- |
| linear probe, 10 classes | $512\cdot10+10$ | 5,130 |
| linear probe, 200 classes | $512\cdot200+200$ | 102,600 |
| ResNet-18's own ImageNet head (1,000 classes) | $512\cdot1000+1000$ | 513,000 |

### In PyTorch

The notebook has no code. A sketch with the APIs of earlier lectures ([[4-pytorch-training/nn-module|nn.Module]], the [[4-pytorch-training/training-loop|training loop]], the pretrained ResNet-18 of [[1-foundations/what-is-machine-learning#the-lecture-1-demo-a-pretrained-resnet-18|Lecture 1]]):

```python
backbone = torchvision.models.resnet18(weights='DEFAULT')
backbone.fc = nn.Identity()            # output the 512 features
backbone.requires_grad_(False)         # freeze every backbone weight
backbone.eval()                        # batch norm uses stored statistics

probe = nn.Linear(512, n_classes)      # the only trainable layer
optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)

for x, y in train_loader:
    with torch.no_grad():
        h = backbone(x)                # (B, 512) features
    loss = F.cross_entropy(probe(h), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

- [`nn.Identity`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Identity.html) replaces ResNet-18's final layer, a `Linear(512, 1000)`, so the network returns its 512-dimensional pooled features.
- [`requires_grad_(False)`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.requires_grad_) freezes every parameter of the backbone; the optimizer only receives the probe's parameters.
- `backbone.eval()` matters even though nothing in the backbone trains: in train mode [[5-deep-networks/batch-normalization|batch norm]] would normalize with each batch's statistics and update its running averages.
- Because the backbone never changes, its features can also be computed once for the whole data set and stored; training the probe is then plain logistic regression on a table of vectors.

> [!warning] These weights are not self-supervised
> torchvision's `ResNet18_Weights.DEFAULT` come from **supervised** training on labelled ImageNet. The code is the same for a self-supervised backbone: load its weights (from a SimCLR, DINO or rotation-trained model) instead.

## Freezing or fine-tuning

| | linear probe (frozen) | fine-tuning |
| --- | --- | --- |
| what trains | the head only | head and backbone (often a smaller learning rate for the backbone) |
| labelled data needed | little | more |
| compute | low; features can be cached | a full backward pass through the backbone |
| risk | features may not fit the task | [[4-pytorch-training/underfitting-and-overfitting\|overfitting]] a small data set, losing what pre-training learned |
| what it tells you | how good the pre-trained features are | how good the model can get on this task |

Between the two: freeze the early layers and fine-tune the last few, or put a small MLP head (instead of one linear layer) on a frozen backbone.

> [!note] Which layer's features (from the papers, not the notebook)
> - **RotNet** (Gidaris et al.): on CIFAR-10, classifiers trained on frozen features did best on the **second** of four convolutional blocks; later blocks had specialized in predicting rotations.
> - **SimCLR** (Chen et al.): the network is a ResNet encoder $f$ followed by a small MLP projection head $g$, and the contrastive loss is applied to $z = g(h)$. After pre-training $g$ is thrown away and $h = f(x)$ is used downstream; in linear evaluation $h$ beat $z$ by more than 10%. See [[10-self-supervised-learning/contrastive-learning#simclr|SimCLR]].
> - The general lesson: the layers closest to the pretext loss learn what the pretext task needs. The useful, general features are often a little further back.

## Foundation models

The notebook's second example is richer: video from many traffic cameras in a city. Pre-training one model on pretext tasks over all that video gives features that are "simultaneously valuable for several supervised machine learning problems": vehicle detection, pedestrian counting, velocity estimation, weather prediction. Each needs only its own head and a modest labelled set.

That is the idea behind **foundation models**: intensive self-supervision on a large data source produces a backbone that is the foundation for many tasks on that kind of data. The lecture stops there ("a rich topic that could be the focus of several lectures or even entire courses"). Examples elsewhere on this site:

- Large language models: Transformer decoders pre-trained on [[10-self-supervised-learning/pretext-tasks#missing-and-next-words|next-word prediction]].
- **CLIP** and **DINO**, two of the contrastive works the lecture lists ([[10-self-supervised-learning/contrastive-learning#three-landmark-methods|contrastive learning]]). CLIP's text encoder is the frozen text encoder of several image generators ([[8-diffusion-models/modern-image-generators|modern image generators]]).

> [!trap] Common mistakes
> - **Forgetting to freeze.** If the backbone's parameters are passed to the optimizer, or `requires_grad` is left on, you are fine-tuning, not probing.
> - **Leaving the backbone in train mode.** Batch-norm statistics drift even when no weight is updated by the optimizer.
> - **Keeping the pretext head.** The 4 rotation outputs are useless for bird species. Replace the head; keep the backbone.
> - **Reading a low linear-probe score as "the backbone is useless".** Features can be good but not linearly separable; a small MLP head or fine-tuning may still work. A linear probe is a strict test.

## PyTorch docs

- [`torchvision.models.resnet18`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) — a standard backbone; its `fc` layer is the head to replace.
- [`torch.nn.Identity`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Identity.html) — pass the features straight through.
- [`torch.nn.Module.requires_grad_`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.requires_grad_) — freeze or unfreeze a whole module.
- [`torch.nn.Module.eval`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval) — batch norm and dropout in inference mode.
- [`torch.no_grad`](https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html) — compute features without building a graph.
- [`torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) — the linear probe itself.
- [`torch.nn.functional.cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) — the probe's loss.
- [Transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) — fine-tuning and fixed-feature-extractor variants worked end to end.

Related: [[10-self-supervised-learning/self-supervised-learning|Self-supervised learning]] · [[10-self-supervised-learning/pretext-tasks|Pretext tasks]] · [[10-self-supervised-learning/contrastive-learning|Contrastive learning]] · [[3-linear-models/multiclass-logistic-regression|Multi-class logistic regression]] · [[5-deep-networks/cnn-architectures|CNN architectures]]
