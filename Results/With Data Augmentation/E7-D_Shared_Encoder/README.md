# E7-D training augmentation: formal results

Train on the original 291,508-image SD v1.4 training split for 50 epochs using frozen CLIP and the original E7-D trainer. Select the minimum clean validation BCE checkpoint (epoch 23). Training conditions are Clean/JPEG65/Resolution112/Blur3 at 25% each, seed 42 with fixed per-image choices. Small resolution assignments use recorded Clean fallback. Both model branches see the same transformed image. See [implementation](../../../Methods/E7-D_Augmented/README.md).

## Clean eight-source test

Primary threshold is 0.5 with score >= threshold. Macro metrics average the eight sources equally. The calibrated threshold was independently selected on calibration data and is also 0.5.

| Model | Accuracy | AUROC | AP |
|---|---:|---:|---:|
| E7-D without augmentation | 0.866892 | 0.993735 | 0.993321 |
| E7-D with augmentation | 0.750069 | 0.945404 | 0.944747 |

The augmented run loses 11.68 percentage points of clean Accuracy. This loss must be reported alongside the perturbation gains. It is not an overall improvement in clean detection.

summary.json and metrics_by_source.csv follow the existing clean-result convention. The unaugmented reference is published in Results/Without Data Augmentation/E7-D_Shared_Encoder. [Robustness comparison](robustness/README.md) evaluates both checkpoints on matched transformed images. [Exploratory studies](exploratory_pilots/README.md) use validation images only and are separate from the formal test results.

## Publication and limitations

publication_provenance.json records input identities, checkpoint hashes, historical code hashes and hashes of excluded prediction files. The publication audit recomputed metrics from local per-image records and checked ordered path/label/image hashes against the original test manifest. It also compared transformed pixel hashes and DCT coordinates between augmented and unaugmented evaluations. Files listed in publication_files.json are the small published artifacts, not the entire original run.

Checkpoints, per-image predictions, feature caches, datasets and reference packages are retained outside Git. Request them from the experiment owner for independent reproduction. This is a single-seed formal comparison; no statistical significance or universal architecture benefit is claimed. Model confidence scores have not been demonstrated to be calibrated probabilities of correctness.
