Fixed Data-Split Indices
This directory contains the fixed NumPy index arrays used by the corrected ETID-v2 ViT-B/16 data-scale sweep.

Files
train_indices_25.npy: 2,452 nested training samples.
train_indices_50.npy: 4,915 nested training samples.
train_indices_75.npy: 7,371 nested training samples.
train_indices_100.npy: 9,838 full training samples.
validation_indices.npy: 2,108 fixed validation samples.
test_indices.npy: 2,109 fixed held-out test samples.
The training subsets are class-stratified and nested, and no validation or test image appears in any training subset.
