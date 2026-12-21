---
title: "Review II · MLPs, CNNs, RNNs and Transformers"
description: "Review for ECE 364 units 4, 5 and 7 (Lectures 10–11 and 14–21): the course's four past second exams worked problem by problem (parts on topics this course did not cover kept and marked), where the points went, review pages by problem type, a true/false bank, practice problems, a formula sheet, topics outside the course, known errata, and the Lecture 23 review with its learning objectives."
tags: [review]
aliases: ["midterm two", "exam 2", "second midterm", "MT2", "Midterm 2", "Review II", "9-midterm-2/index"]
---

*Review for units [[4-pytorch-training/index|4]], [[5-deep-networks/index|5]] and [[7-transformers/index|7]] (Lectures 10–11 and 14–21, HW 4–6) · built from the course's four past second exams (Midterm 2) with official solutions, the lecture notebooks (with the [[9-review-deep-learning/lecture-23-review|Lecture 23 review]]), the class recordings and HW 4–6 · follows [[6-review-foundations/index|Review I]]*

> [!abstract] In one breath
> Four past exams, two templates, one constant: **30 points of true/false** every time. The **Fall** exams (Prof. Snyder) take one model family per problem and ask you to reason about it: what shape comes out, how many parameters, what is wrong with this code, which model can do this and why. The **Spring** exams (the other section) are shorter drills (a pool or convolution by hand, a parameter count, a two-unit ReLU network) and one 15-point module to write (attention, then an encoder layer). Almost nothing needs heavy arithmetic. [[9-review-deep-learning/fall-2025|Fall 2025]] is the closest to the course as taught in Fall 2026: same instructor, same lectures, nothing outside the material. In the review lecture the instructor called it "perfectly calibrated" for the content and said code questions come "in pieces and subparts".

## The past exams, worked

| Exam | Problems | Outside the course | Page |
|---|---|---|---|
| Fall 2024 (Kamalabadi, Snyder) | T/F · `Dataset`, `DataLoader`, SGD arguments · a custom block as an `nn.Module` · a conv layer and a max pool · activations | 1(a), (i), (j), 5(c) | [[9-review-deep-learning/fall-2024\|Fall 2024]] |
| Fall 2025 (Snyder) | T/F · conv/pool shapes and augmentations · a new RNN layer with a bug · a broken mask and $QK^\top$ by hand · MLP vs CNN vs ViT | nothing | [[9-review-deep-learning/fall-2025\|Fall 2025]] |
| Spring 2025 | T/F · underfitting from a loss plot · max pool · MLP shapes and count · ReLU net for $mx+b$ · an attention module | 1(a), (b), (d), (k), (n), 6 | [[9-review-deep-learning/spring-2025\|Spring 2025]] |
| Spring 2026 | T/F · SGD vs GD paths · a strided convolution · MLP shapes and count · ReLU net for $\lvert x\rvert$ · an encoder layer | 1(d), (e), (g), (h), (i), (k), 6 | [[9-review-deep-learning/spring-2026\|Spring 2026]] |

Every problem is restated with a folded worked solution that matches the official key (and says so where a key slips: [[9-review-deep-learning/errata|errata]]). **The skipped parts are kept too**, each in its place and marked **[skipped]**, with its statement, the official answer and a one-line reason. They cover topics this course did not teach ([[9-review-deep-learning/skipped-topics|topics outside the course]]) and are left out of the review pages and the true/false bank.

## Where the points have been

Parts on the course's material only; points in parentheses.

| Problem type | Fall 24 | Fall 25 | Spr 25 | Spr 26 | Review page |
|---|---|---|---|---|---|
| true/false | Q1 (21 of 30) | Q1 (30) | Q1 (20 of 30) | Q1 (18 of 30) | [[9-review-deep-learning/true-false\|T/F bank]] |
| sizes, shapes, parameter counts; a pool or conv by hand | Q3(a), Q4 (15) | Q2(a) (5), Q3(a) (8), Q5(a)–(b) (11) | Q3 (10), Q4 (10) | Q3 (10), Q4 (10) | [[9-review-deep-learning/review-sizes-and-parameters\|sizes and parameters]] |
| write or debug a module; `Dataset`, `DataLoader`, SGD | Q2 (20), Q3(b)–(c) | Q3(b) (7) | Q7 (15) | Q7 (15) | [[9-review-deep-learning/review-pytorch-modules\|modules and data]] |
| recurrent networks | T/F | Q3 (15) | T/F | – | [[9-review-deep-learning/review-recurrent-networks\|recurrent networks]] |
| attention and Transformers | – | Q4 (15), T/F | Q7 (15), T/F | Q7 (15), T/F | [[9-review-deep-learning/review-attention-and-transformers\|attention and Transformers]] |
| explain: activations, loss curves, optimizers, regularizers | Q5(a)–(b) | Q2(b) (12) | Q2 (10), Q5 (10) | Q2 (10), Q5 (10) | [[9-review-deep-learning/review-training-and-activations\|training and activations]] |
| which model, and why | T/F | Q5(c)–(d) (12) | T/F | T/F | [[9-review-deep-learning/review-choosing-models\|choosing a model]] |

> [!key] What this tells you
> - **True/false is 30 points on every exam.** Thirty-six real items on the course's material are in the [[9-review-deep-learning/true-false|bank]]; half of them are False.
> - **Every exam has a size-and-count problem and a write-the-module problem.** Both are mechanical once practised.
> - **The Fall exams add reasoning about a new block or a comparison**: a layer the lectures never showed (Fall 2024 Q3, Fall 2025 Q3), a formula that is subtly wrong (Fall 2025 Q4(a)), three models side by side (Fall 2025 Q5).
> - **Transformers arrived on the exams with Fall 2025.** Fall 2024 has none, because that exam came before them in the term.

## Review by problem type

1. [[9-review-deep-learning/review-sizes-and-parameters|Sizes, shapes and parameter counts]] — HW4 Q2, HW5 Q1–Q2; Lectures 14–17, 20–21
2. [[9-review-deep-learning/review-pytorch-modules|Writing modules and data pipelines]] — HW4 Q1–Q2, HW6 Q1; Lectures 10–11 and on
3. [[9-review-deep-learning/review-recurrent-networks|Recurrent networks]] — HW6 Q1; Lecture 17
4. [[9-review-deep-learning/review-attention-and-transformers|Attention and Transformers]] — HW6 Q2; Lectures 19–21
5. [[9-review-deep-learning/review-training-and-activations|Training behaviour and activations]] — HW4, HW5 Q3; Lectures 10–11, 14, 16
6. [[9-review-deep-learning/review-choosing-models|Choosing a model]] — HW5 Q3, HW6 Q3; all of it

Then: [[9-review-deep-learning/true-false|true/false bank]] · [[9-review-deep-learning/practice-problems|practice problems]] · [[9-review-deep-learning/formula-sheet|formula sheet]] · [[9-review-deep-learning/skipped-topics|topics outside the course]] · [[9-review-deep-learning/errata|typos in the sources]] · [[9-review-deep-learning/lecture-23-review|Lecture 23, the in-class review]].

> [!tip] Sources
> The four past exams with their official solutions (Fall 2024, Fall 2025, Spring 2025, Spring 2026), the class recordings, the lecture notebooks for Lectures 10–23 and the HW 4–6 problem sets. None of them is copied into this site.
