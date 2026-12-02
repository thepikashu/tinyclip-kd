# TinyCLIP: Compressing Vision-Language Models

This will be a 6-week guided project on **Knowledge Distillation (KD)**: compressing large models into small, fast "student" networks. The project ends with each mentee distilling CLIP into their own TinyCLIP.

**Mentors:** N.K Vishwaajith · Yashasvee Taiwade

---

## How this project works

- Every week has **Reading** (research papers), **Watch** (optional videos might not be there every week) and an **Assignment** (code to submit)
- Submit each assignment as a folder `weekN/` in your own fork of this repo, with a short `REPORT.md` which will include results table and 3–5 lines of observations
- We will have weekly check-in call with the mentors; doubts can go on the project group anytime
- Compute: everything is sized for **free Colab / Kaggle GPUs** (T4); Kaggle gives ~30 GPU-hrs/week, which is plenty

## Week 0: Setup (do before Week 1)

- [ ] Python 3.10+, PyTorch 2.x, `torchvision`, `matplotlib`, `tqdm`
- [ ] Make a Kaggle account and verify your phone number (needed for GPU access)
- [ ] Brush up if needed:
  - PyTorch basics: [Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
  - Softmax, cross-entropy, KL divergence: any short refresher; make sure you can write KL(p‖q) from memory
  - CNNs and ResNets: [CS231n notes on CNNs](https://cs231n.github.io/convolutional-networks/)

---

## Week 1: Knowledge Distillation Fundamentals

**Goal:** Understand *why* a small model learns better from a big model's soft predictions than from hard labels alone, and implement vanilla KD.

### Reading
1. **Hinton, Vinyals, Dean (2015). *Distilling the Knowledge in a Neural Network.*** [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
   The founding paper. Focus on: soft targets, temperature `T`, why the loss is scaled by `T²`, and "dark knowledge".
2. **Gou et al. (2021). *Knowledge Distillation: A Survey.*** [arXiv:2006.05525](https://arxiv.org/abs/2006.05525)
   Read Sections 1–2 (the knowledge types: response-based, feature-based, relation-based). This is the map for the whole project.
3. **PyTorch official tutorial: Knowledge Distillation.** [pytorch.org tutorial](https://pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
   A runnable reference for the assignment below.

### Key ideas to be able to explain
- Softmax with temperature: `softmax(z / T)`. What happens as `T → 0` and `T → ∞`?
- KD loss: `L = α · CE(y, student) + (1 − α) · T² · KL(softmax(t/T) ‖ softmax(s/T))`
- Why do soft labels carry more information than one-hot labels? (Hint: "a 2 that looks like a 7")

### Assignment 1: Vanilla KD on CIFAR-10
1. Train a **teacher**: ResNet-18 (from `torchvision`, adapted to 32×32) on CIFAR-10 for ~30 epochs. Target ≥ 90% test accuracy.
2. Define a **student**: a small CNN (~3 conv layers, < 0.5M params).
3. Train the student **three ways** with the same epochs and optimizer:
   - (a) from scratch with hard labels only
   - (b) with KD loss, `T = 4`, `α = 0.1`
   - (c) with KD loss, sweeping `T ∈ {1, 2, 4, 8}`
4. Report: a table of test accuracy for (a)–(c), parameter counts of teacher vs. student, and a plot of accuracy vs. `T`.
5. **Bonus:** plot the teacher's softened probability vector for a few test images at `T = 1` and `T = 4`. What "dark knowledge" do you see?

**Deliverable:** `week1/` with code (notebook or `.py`), `REPORT.md`, and plots.

---

## Upcoming weeks (resources released weekly)

| Week | Topic | Key papers |
|---|---|---|
| 2 | Feature & relational KD; intro to CLIP | FitNets [1412.6550](https://arxiv.org/abs/1412.6550) · Attention Transfer [1612.03928](https://arxiv.org/abs/1612.03928) · Relational KD [1904.05068](https://arxiv.org/abs/1904.05068) · CLIP [2103.00020](https://arxiv.org/abs/2103.00020) |
| 3 | Working with CLIP: zero-shot classification, embeddings, the teacher pipeline | [open_clip](https://github.com/mlfoundations/open_clip) · [OpenAI CLIP repo](https://github.com/openai/CLIP) |
| 4 | Distilling CLIP: similarity-matrix / feature / contrastive-relational distillation | CLIP-KD [2307.12732](https://arxiv.org/abs/2307.12732) · TinyCLIP [2309.12314](https://arxiv.org/abs/2309.12314) |
| 5 | Benchmarking: zero-shot accuracy, retrieval, size & latency trade-offs | MobileCLIP [2311.17049](https://arxiv.org/abs/2311.17049) |
| 6 | Deployment (ONNX export, latency), final report & presentation | — |

**Final deliverable:** your own distilled TinyCLIP student, a benchmark report comparing the distillation methods you tried, and a short presentation.
