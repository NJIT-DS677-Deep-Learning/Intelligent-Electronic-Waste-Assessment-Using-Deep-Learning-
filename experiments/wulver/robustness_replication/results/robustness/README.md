# Final Robustness Evaluation

This directory contains the completed Gaussian noise
and rotation evaluation results.

## Models

- ResNet50
- ViT-B/16

## Evaluation

- Test images: 2,109
- Gaussian noise: 0.05, 0.10, 0.20
- Rotation: 15, 30, 45 degrees

## Results

- clean_results.csv
- noise_results.csv
- rotation_results.csv
- all_robustness_results.csv

## Conclusion

ViT-B/16 showed greater resistance to Gaussian noise.

ResNet50 showed greater stability under image rotation.

Neither architecture was universally superior.
