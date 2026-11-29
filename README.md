                                 # Intelligent Electronic Waste Assessment and Recycling Using Deep Learning

## DS677 Deep Learning - Industry Application Track

**Student:** Mathany Elhassan

---
# Intelligent Electronic Waste Assessment and Recycling Using Deep Learning

## DS677 Deep Learning - Industry Application Track

**Student:** Mathany Elhassan

---

# Project Overview

Electronic waste (e-waste) is one of the fastest-growing waste streams worldwide. Many discarded electronic devices still contain reusable, repairable, or recyclable components. Manual inspection is time-consuming and may lead to inconsistent decisions.

This project investigates whether Deep Learning models can automatically classify electronic waste components from images and support future recycling, repair, and reuse decision-support systems.

---

# Research Question

Can a Vision Transformer (ViT) achieve higher classification performance than a ResNet50 baseline on the ETID-v2 dataset while maintaining robustness under realistic image perturbations?

---

# Claim Statement

We hypothesize that a Vision Transformer (ViT-B/16) based electronic waste assessment system can outperform a ResNet50 baseline in terms of Accuracy and Macro-F1 score while maintaining strong robustness under image perturbations such as noise and rotation.

---

# Dataset

## E-Tadweer Image Dataset Version 2 (ETID-v2)

Dataset Statistics:

- Total Images: 14,055
- Total Classes: 23

Example Categories:

- Battery
- Laptop
- Mobile
- Mouse
- Keyboard
- PCB
- Capacitor
- Headphone
- Resistor
- Charger Adaptor
- LED
- And additional electronic waste categories

---

# Models

## Baseline Model

ResNet50 (Transfer Learning)

## Main Model

Vision Transformer (ViT-B/16)

---

# Experiments

## 1. Baseline Comparison

Compare:

- ResNet50
- Vision Transformer (ViT)

Metrics:

- Accuracy
- Precision
- Recall
- Macro-F1

---

## 2. Robustness Study

Evaluate model performance under:

### Gaussian Noise

- Noise Level 0.05
- Noise Level 0.10
- Noise Level 0.20

### Rotation

- 15°
- 30°
- 45°

---

## 3. Data Scale Sweep

Train using:

- 25% of training data
- 50% of training data
- 75% of training data
- 100% of training data

---

# Current Results

## ResNet50 Baseline

Best Validation Accuracy:

**98.62%**

Classification Performance:

| Metric | Score |
|----------|----------|
| Accuracy | 97.34% |
| Precision | 97.42% |
| Recall | 96.76% |
| Macro-F1 | 97.04% |

The model achieved strong performance across 23 electronic waste categories and serves as the baseline for Vision Transformer experiments.

# Repository Structure

```text
report/
    Final report and project documentation

src/
    Training, evaluation, and model code

src/models/
    ResNet50 and ViT implementations

experiments/
    Experimental results and analysis

demo/
    Demonstration notebooks

```

---

# Future Work

- Vision Transformer Training
- Robustness Evaluation
- Data Scale Sweep
- Comparative Analysis
- Circular Economy Decision Support Layer

---

# Author

Mathany Elhassan

DS677 Deep Learning

New Jersey Institute of Technology (NJIT)

---



