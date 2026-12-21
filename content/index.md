---
title: "ECE 364 · Programming Methods for Machine Learning"
description: "Archived course notes for ECE 364 (Fall 2026, Illinois), organized by topic: tensors, matrix calculus, gradient descent and backpropagation, linear and logistic regression, PyTorch training, MLPs, CNNs and RNNs, embeddings, attention, Transformers and Vision Transformers, training practice, and self-supervised and contrastive learning — each page with the must-know summary, diagrams, code from the lecture notebooks and links to the PyTorch docs — plus two review sections with past exams worked."
tags: [unit]
---

*Archived course-notes site for **ECE 364 — Programming Methods for Machine Learning** (University of Illinois, Fall 2026). The notes are complete and no longer updated.*

The notes are built from the lecture notebooks and organized **by topic, not by lecture**: each page explains one idea, lists what you should know about it, and shows the math, a diagram and the PyTorch code. Every API mentioned links to the [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html).

> [!tip] How to use this site
> - Start a topic from its **unit page** below, or go from a lecture to its topics with [[lectures|Lectures → topics]].
> - Every topic page opens with **In one breath** (the whole idea) and **What you should know** (the checklist), and ends with the **PyTorch docs** it uses. Pages for Lectures 14–22 also have **From the lecture**: the lecturer's main points, calculation shortcuts and analogies, from the class recordings.
> - The two **review** sections ([[6-review-foundations/index|Review I]] and [[9-review-deep-learning/index|Review II]]) work the course's past exams problem by problem, with review pages by problem type, a formula sheet, a true/false bank and practice problems.
> - Hover a link for a preview; the graph view (top right) shows how topics connect.

## Course map

### [[1-foundations/index|1 · Foundations]] — Lectures 1–2
What machine learning is, and PyTorch tensors: [[1-foundations/what-is-machine-learning|What is ML]] · [[1-foundations/tensors|Tensors]] · [[1-foundations/storage-and-views|Storage and views]] · [[1-foundations/indexing-and-slicing|Indexing and slicing]] · [[1-foundations/broadcasting|Broadcasting]] · [[1-foundations/linear-algebra-in-pytorch|Linear algebra in PyTorch]]

### [[2-calculus-and-optimization/index|2 · Calculus and optimization]] — Lectures 3–6
Derivatives of vectors and matrices, and how PyTorch computes them: [[2-calculus-and-optimization/gradients-and-partial-derivatives|Gradients]] · [[2-calculus-and-optimization/matrix-calculus|Matrix calculus]] · [[2-calculus-and-optimization/primal-optimization|Primal optimization]] · [[2-calculus-and-optimization/gradient-descent|Gradient descent]] · [[2-calculus-and-optimization/computational-graphs|Computational graphs]] · [[2-calculus-and-optimization/backpropagation|Backpropagation]] · [[2-calculus-and-optimization/autograd|Autograd]] · [[2-calculus-and-optimization/fitting-models-with-gradient-descent|Fitting models with GD]]

### [[3-linear-models/index|3 · Linear models]] — Lectures 7–9, 11
Regression and classification with models linear in their weights: [[3-linear-models/linear-regression|Linear regression]] · [[3-linear-models/multiple-linear-regression|Multiple linear regression]] · [[3-linear-models/basis-function-regression|Basis-function regression]] · [[3-linear-models/computational-cost|Computational cost]] · [[3-linear-models/ridge-regression|Ridge regression]] · [[3-linear-models/logistic-regression|Logistic regression]] · [[3-linear-models/binary-cross-entropy|Binary cross-entropy]] · [[3-linear-models/multiclass-logistic-regression|Multi-class logistic regression]]

### [[4-pytorch-training/index|4 · Training with PyTorch]] — Lectures 10–11, 14, 22
The machinery every model uses: [[4-pytorch-training/nn-module|nn.Module]] · [[4-pytorch-training/loss-functions|Loss functions]] · [[4-pytorch-training/optimizers|Optimizers]] · [[4-pytorch-training/learning-rate-schedulers|LR schedulers]] · [[4-pytorch-training/training-loop|The training loop]] · [[4-pytorch-training/datasets-and-dataloaders|Datasets and DataLoaders]] · [[4-pytorch-training/experimental-setup|Experimental setup]] · [[4-pytorch-training/gpu-training|GPU training]] · [[4-pytorch-training/underfitting-and-overfitting|Underfitting and overfitting]] · [[4-pytorch-training/tensorboard-and-logging|TensorBoard and logging]]

### [[5-deep-networks/index|5 · Deep networks]] — Lectures 14–17
- **MLPs:** [[5-deep-networks/multilayer-perceptrons|Multilayer perceptrons]] · [[5-deep-networks/activation-functions|Activation functions]]
- **CNNs:** [[5-deep-networks/convolution|Convolution]] · [[5-deep-networks/convolutional-layers|Convolutional layers]] · [[5-deep-networks/pooling|Pooling]] · [[5-deep-networks/cnn-architectures|CNN architectures]] · [[5-deep-networks/branching-and-inception|Branching and Inception]] · [[5-deep-networks/residual-connections|Residual connections]]
- **Dense prediction and training tricks:** [[5-deep-networks/fully-convolutional-networks|Fully convolutional networks]] · [[5-deep-networks/semantic-segmentation|Semantic segmentation]] · [[5-deep-networks/data-augmentation|Data augmentation]] · [[5-deep-networks/batch-normalization|Batch normalization]] · [[5-deep-networks/dropout|Dropout]]
- **Sequences:** [[5-deep-networks/recurrent-neural-networks|Recurrent neural networks]] · [[5-deep-networks/bidirectional-and-stacked-rnns|Bidirectional and stacked RNNs]] · [[5-deep-networks/lstm-and-gru|LSTM and GRU]]

### [[7-transformers/index|7 · Transformers]] — Lectures 18–21
- **Text as input:** [[7-transformers/text-encodings-and-embeddings|Text encodings and learned embeddings]] · [[7-transformers/tokenization|Tokenization and vocabulary]]
- **Translation and attention:** [[7-transformers/sequence-to-sequence-rnns|Sequence-to-sequence RNNs]] · [[7-transformers/attention|Attention]]
- **The Transformer:** [[7-transformers/transformer-architecture|Architecture]] · [[7-transformers/layer-norm-and-feed-forward|LayerNorm and FFN]] · [[7-transformers/positional-encoding|Positional encoding]] · [[7-transformers/multi-head-attention|Multi-head attention]] · [[7-transformers/attention-is-all-you-need|Paper guide: Attention Is All You Need]]
- **Beyond translation (Lecture 21):** [[7-transformers/pytorch-transformer-layers|PyTorch's Transformer layers]] · [[7-transformers/text-classification-with-transformers|Text classification with a `<CLS>` token]] · [[7-transformers/vision-transformer|Vision Transformer]]

### [[8-diffusion-models/index|8 · Diffusion models]] — beyond the lectures
How image generators reverse a noising process: [[8-diffusion-models/brownian-motion-and-forward-diffusion|Forward diffusion]] · [[8-diffusion-models/reverse-time-sde-and-score-matching|Reverse-time SDE and score matching]] · [[8-diffusion-models/ddpm|DDPM]] · [[8-diffusion-models/fast-sampling-ddim-and-ode-solvers|Fast sampling]] · [[8-diffusion-models/guidance-and-latent-diffusion|Guidance and latent diffusion]] · [[8-diffusion-models/flow-matching-and-rectified-flow|Flow matching]] · [[8-diffusion-models/modern-image-generators|Modern image generators]]

### [[10-self-supervised-learning/index|10 · Self-supervised learning]] — Lecture 25
Learning from unlabelled data with pretext tasks, then reusing the trained backbone: [[10-self-supervised-learning/self-supervised-learning|Self-supervised learning]] · [[10-self-supervised-learning/pretext-tasks|Pretext tasks]] · [[10-self-supervised-learning/pretraining-and-linear-probes|Pre-training and linear probes]] · [[10-self-supervised-learning/contrastive-learning|Contrastive learning]]

### [[6-review-foundations/index|Review I · Tensors to logistic regression]] — units 1–3
- **Past exams, worked:** [[6-review-foundations/fall-2024|Fall 2024]] · [[6-review-foundations/spring-2025|Spring 2025]] · [[6-review-foundations/fall-2025|Fall 2025]] · [[6-review-foundations/spring-2026|Spring 2026]]
- **By problem type:** [[6-review-foundations/review-tensors|Tensors and views]] · [[6-review-foundations/review-gradient-descent|Matrix calculus and GD by hand]] · [[6-review-foundations/review-computational-graphs|Computational graphs]] · [[6-review-foundations/review-autograd|Autograd and find-the-bug]] · [[6-review-foundations/review-linear-regression|Linear regression]] · [[6-review-foundations/review-logistic-regression|Logistic regression]]
- **Drill:** [[6-review-foundations/formula-sheet|Formula sheet]] · [[6-review-foundations/true-false|True/false bank]] · [[6-review-foundations/practice-problems|Practice problems]] · [[6-review-foundations/spring-only-topics|Spring-only topics]] · [[6-review-foundations/errata|Typos in the sources]]

### [[9-review-deep-learning/index|Review II · MLPs, CNNs, RNNs and Transformers]] — units 4, 5, 7
- **Past exams, worked:** [[9-review-deep-learning/fall-2024|Fall 2024]] · [[9-review-deep-learning/spring-2025|Spring 2025]] · [[9-review-deep-learning/fall-2025|Fall 2025]] · [[9-review-deep-learning/spring-2026|Spring 2026]]
- **By problem type:** [[9-review-deep-learning/review-sizes-and-parameters|Sizes and parameter counts]] · [[9-review-deep-learning/review-pytorch-modules|Writing modules and data pipelines]] · [[9-review-deep-learning/review-recurrent-networks|Recurrent networks]] · [[9-review-deep-learning/review-attention-and-transformers|Attention and Transformers]] · [[9-review-deep-learning/review-training-and-activations|Training behaviour and activations]] · [[9-review-deep-learning/review-choosing-models|Choosing a model]]
- **Drill:** [[9-review-deep-learning/formula-sheet|Formula sheet]] · [[9-review-deep-learning/true-false|True/false bank]] · [[9-review-deep-learning/practice-problems|Practice problems]] · [[9-review-deep-learning/skipped-topics|Topics outside the course]] · [[9-review-deep-learning/errata|Typos in the sources]]
- **Review lecture:** [[9-review-deep-learning/lecture-23-review|Lecture 23, with the learning objectives]]
