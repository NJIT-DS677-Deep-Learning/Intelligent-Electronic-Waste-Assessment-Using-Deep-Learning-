# Results Summary

This directory contains the final result tables and replication-anchor outputs used throughout the project report.

## Files

### comparison_table.csv

Final comparison between ResNet50 and ViT-B/16 on the ETID-v2 dataset.

Metrics reported:

- Accuracy
- Precision
- Recall
- Macro-F1

### replication_results.csv

Replication-anchor experiment results obtained on the CIFAR-10 benchmark dataset.

### replication_results.json

Machine-readable version of the replication-anchor results.

## Main Findings

### ETID-v2

| Model | Accuracy | Precision | Recall | Macro-F1 |
|---------|---------:|---------:|---------:|---------:|
| ResNet50 | 97.34% | 97.42% | 96.76% | 97.04% |
| ViT-B/16 | 98.53% | 98.42% | 97.74% | 98.05% |

### Replication Anchor (CIFAR-10)

| Model | Accuracy | Macro-F1 |
|---------|---------:|---------:|
| ViT-B/16 | 98.87% | 98.87% |

The replication-anchor experiment confirms that the implementation pipeline behaves correctly on a standard benchmark dataset before interpreting the ETID-v2 results.Summary tables and comparison metrics.
