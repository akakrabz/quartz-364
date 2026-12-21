---
title: "Review I · Tensors to logistic regression"
description: "Review for ECE 364 units 1–3 (Lectures 2–9): the course's four past first exams worked problem by problem, where the points went, review pages by problem type, a true/false bank, practice problems, a formula sheet, the topics only the Spring exams covered, and known errata."
tags: [review]
aliases: ["Midterm 1", "MT1", "Exam 1", "exam 1 guide", "Review I", "6-midterm-1/index"]
---

*Review for units [[1-foundations/index|1]]–[[3-linear-models/index|3]] (Lectures 2–9, HW 1–3) · built from the course's four past first exams (Midterm 1) with official solutions, the lecture notebooks (with the [[lectures|Lecture 12 review]]) and HW 1–3 · continues in [[9-review-deep-learning/index|Review II]]*

> [!abstract] In one breath
> Four past exams, two templates. The **Fall** exams (written by Prof. Snyder, who also writes the homework) go *tensor code → gradient descent by hand → computational graph → linear regression → (logistic regression)*, with a T/F block in Fall 2025. The **Spring** exams (another section) share the first three and add SVMs and `nn.Module`/`DataLoader` code. Every exam had a computational graph and a two-step gradient-descent problem: **30–40 points** from those two alone. The questions lean on concepts and math more than on code syntax, in a mix of free response, fill-in-the-code, multiple choice and T/F.

## The past exams, worked

| exam | problems | page |
|---|---|---|
| Fall 2024 (Kamalabadi, Snyder) | slicing · list indexing and `y.T @ x` · GD on $(x+3y)^2+(x-2)^2$ · graph · weighted least squares | [[6-review-foundations/fall-2024\|Fall 2024]] |
| Fall 2025 (Snyder) | T/F · `cat`/`stack` and a mask · GD on $(x^\top x-3)^2$ · graph · linear-regression calls · logistic regression | [[6-review-foundations/fall-2025\|Fall 2025]] |
| Spring 2025 | slicing · a GD bug · $\partial x^\top x/\partial x$ · SVM · logic table · GD · gradient accumulation · graph | [[6-review-foundations/spring-2025\|Spring 2025]] |
| Spring 2026 | T/F · slicing · a GD bug · $\partial a^\top x/\partial x$ · SVM · logic table · GD · `Dataset`/`nn.Module` · log-softmax graph | [[6-review-foundations/spring-2026\|Spring 2026]] |

Every problem is restated with a folded worked solution that matches the official key (and says so where the key slips — see [[6-review-foundations/errata|errata]]).

## Where the points have been

| problem type | Fall 24 | Fall 25 | Spr 25 | Spr 26 | review page |
|---|---|---|---|---|---|
| computational graph: node values → local partials → adjoints | 25 | 25 | 21 | 18 | [[6-review-foundations/review-computational-graphs\|graphs]] |
| find the gradient, then two steps of gradient descent by hand | 15 | 15 | 15 | 12 | [[6-review-foundations/review-gradient-descent\|gradient descent]] |
| tensor indexing, shapes, views, boolean masks | 25 | 10 | 24 | 14 | [[6-review-foundations/review-tensors\|tensors]] |
| linear regression: gradient and closed form, build $\Phi$, choose $\lambda$ | 35 | 15 | – | – | [[6-review-foundations/review-linear-regression\|linear regression]] |
| logistic regression: which $w$ classifies, max likelihood, one-vs-all $W$ | – | 20 | – | – | [[6-review-foundations/review-logistic-regression\|logistic regression]] |
| true/false concepts | – | 15 | – | 12 | [[6-review-foundations/true-false\|T/F bank]] |
| matrix-calculus one-liner ($\partial x^\top x/\partial x$, $\partial a^\top x/\partial x$) | in Q3 | in Q3 | 5 | 6 | [[6-review-foundations/review-gradient-descent#matrix-calculus\|matrix calculus]] |
| find the bug in a PyTorch gradient-descent loop | – | – | 5 | 6 | [[6-review-foundations/review-autograd\|autograd]] |
| SVM margins, logic-table classifier, `nn.Module`/`DataLoader` code | – | – | 30 | 37 | [[6-review-foundations/spring-only-topics\|Spring-only]] |

> [!key] What this tells you
> - All four exams had a **computational-graph** problem and a **two-step gradient-descent** problem.
> - Both Fall exams follow one template: indexing code → gradient descent → computational graph → linear regression → (logistic regression).
> - The Spring exams stapled a formula sheet to the back; the Fall exams had none, so know the [[6-review-foundations/formula-sheet|formula sheet]] without looking.

## Review by problem type

1. [[6-review-foundations/review-tensors|Tensors, shapes, views and masks]] — HW1, Lecture 2
2. [[6-review-foundations/review-gradient-descent|Matrix calculus and gradient descent by hand]] — HW1 Q5, HW2 Q1, Lectures 3–4, 6
3. [[6-review-foundations/review-computational-graphs|Computational graphs and backpropagation]] — HW2 Q2–Q3, Lecture 5
4. [[6-review-foundations/review-autograd|Autograd in code and find-the-bug]] — Lectures 5, 6, 9
5. [[6-review-foundations/review-linear-regression|Linear regression, features and ridge]] — HW3 Q1–Q2, Lectures 7–8
6. [[6-review-foundations/review-logistic-regression|Logistic regression and multi-class]] — HW3 Q3–Q6, Lectures 8–9

Then: [[6-review-foundations/true-false|true/false bank]] · [[6-review-foundations/practice-problems|practice problems]] · [[6-review-foundations/formula-sheet|formula sheet]] · [[6-review-foundations/spring-only-topics|Spring-only topics]] · [[6-review-foundations/errata|typos in the sources]].

> [!tip] Sources
> The four past exams with their official solutions (Fall 2024, Fall 2025, Spring 2025, Spring 2026), an earlier Exam 1 study guide, the lecture notebooks for Lectures 1–12 (including the Lecture 12 review) and the HW 1–3 problem sets. None of them is copied into this site.
