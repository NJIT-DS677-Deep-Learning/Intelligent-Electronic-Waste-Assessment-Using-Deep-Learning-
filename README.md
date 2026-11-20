                                 Intelligent Electronic Waste Assessment and Recycling Using Deep Learning
                                            DS677 Deep Learning - Industry Application Track

Student: Mathany Elhassan

Claim Statement:
We claim that a Vision Transformer (ViT) based electronic waste assessment system can achieve higher classification accuracy and Macro-F1 score than a ResNet-50 baseline on the ETID dataset while maintaining robust performance under image noise and rotation perturbations.

Motivation:
Electronic waste is one of the fastest growing waste streams worldwide. Many electronic devices contain reusable components that can still be repaired or reused. Manual inspection is labor-intensive and may lead to inconsistent decisions.

This project investigates whether deep learning models can automatically classify electronic waste from images and support recycling-related decision making.

Dataset:
ETID (E-Tadweer Image Dataset)

Classes:

Battery
Cable
Keyboard
Laptop
Mobile Phone
Mouse
Printed Circuit Board (PCB)
Models Baseline
ResNet50.
Main Model:
Vision Transformer (ViT-B/16)
Experiments:
Baseline Comparison
Compare ResNet50 and ViT using:

Accuracy
Precision
Recall
Macro-F1 Score
Robustness Probe
Evaluate both models under:

Gaussian Noise
Rotation 15°
Rotation 30°
Rotation 45°
Data Scale Sweep
Train with:

25% Data
50% Data
75% Data
100% Data
Repository Layout
report/ Reports and milestone documents

src/ Training and evaluation code

experiments/ Experimental results and Wulver jobs

demo/ Demonstration notebooks
