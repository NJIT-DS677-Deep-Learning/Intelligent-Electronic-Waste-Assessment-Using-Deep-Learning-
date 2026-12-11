Wulver Data-Scale Logs
This directory stores SLURM standard-output and standard-error logs for the corrected ETID-v2 ViT-B/16 data-scale job array.

Array-task mapping
Task 0: 25% training subset, 2,452 images
Task 1: 50% training subset, 4,915 images
Task 2: 75% training subset, 7,371 images
Expected log filenames
etid_vit_scale_JOBID_0.out
etid_vit_scale_JOBID_0.err
etid_vit_scale_JOBID_1.out
etid_vit_scale_JOBID_1.err
etid_vit_scale_JOBID_2.out
etid_vit_scale_JOBID_2.err
The .out files should preserve epoch-level training and validation metrics, hardware information, SLURM identifiers, and final test results. The .err files should be retained even when empty because the files document successful batch execution.
