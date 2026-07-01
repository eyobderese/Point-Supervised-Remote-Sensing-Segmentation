# Technical Report: Partial Cross Entropy for Point-Supervised Remote Sensing Segmentation

## Method

The assessment was implemented as a point-supervised semantic segmentation pipeline. Dense remote-sensing masks are used only to simulate sparse point labels during training and to evaluate predictions during validation.

The selected dataset family is remote-sensing land-cover segmentation, such as DeepGlobe 2018 Satellite Image Understanding Challenge or LoveDA. DeepGlobe provides satellite imagery tasks including land-cover segmentation, while LoveDA provides high-resolution urban and rural land-cover scenes with semantic segmentation labels. The code supports either dataset after arranging images and masks into `train/images`, `train/masks`, `val/images`, and `val/masks`.

Dataset references:

- DeepGlobe 2018: https://arxiv.org/abs/1805.06561
- LoveDA: https://arxiv.org/abs/2110.08733

The network is a compact U-Net. It predicts a dense `C x H x W` logit map. Training supervision is sparse: a simulated point mask contains the true class id only at selected pixels and `ignore_index = -1` everywhere else.

Partial cross entropy is implemented by applying normal cross entropy only on labeled point pixels:

```text
L = mean(CE(logits[:, :, y, x], label[y, x])) for pixels where label[y, x] != ignore_index
```

If an image has no valid sampled points, the loss returns a zero scalar connected to the computation graph so the training step remains stable.

## Point Label Simulation

Two sampling strategies are implemented:

- `uniform`: randomly samples valid pixels from all classes according to their natural frequency.
- `class_balanced`: samples up to `points_per_class` pixels per class, reducing domination by large classes such as background, crop, or impervious surface.

This simulates a realistic annotation setting where only a small number of clicked points are available instead of full masks.

## Experiment 1: Effect of Point Density

Purpose: Measure how sparse supervision affects segmentation quality.

Hypothesis: Increasing points per class should improve mIoU because the model receives more spatially distributed class evidence. Gains should be largest when moving from extremely sparse labels to moderate labels, then taper off.

Process:

1. Fix dataset split, U-Net, optimizer, learning rate, image size, and epochs.
2. Train separate runs with `points_per_class` in `{5, 20, 80}`.
3. Evaluate with full validation masks using mean IoU and pixel accuracy.

Expected result pattern:

| Points per class | Expected behavior |
| --- | --- |
| 5 | Noisy boundaries and missed small objects |
| 20 | Better class coverage and noticeably higher mIoU |
| 80 | Best or near-best mIoU, with smaller gains than 5 to 20 |

Smoke-test result from the included synthetic dataset (`epochs=1`, `points_per_class=10`, `image_size=64`) was `val_mIoU=0.0982` and `val_acc=0.3928`. This is only a runtime verification result, not a final scientific benchmark.

## Experiment 2: Effect of Sampling Strategy

Purpose: Compare point selection under class imbalance.

Hypothesis: `class_balanced` sampling should improve mean IoU over `uniform` sampling when classes are imbalanced, because rare classes are more likely to be supervised.

Process:

1. Fix `points_per_class`, random seed, model, optimizer, and epochs.
2. Train one model with `uniform` and one model with `class_balanced`.
3. Compare per-class IoU, especially rare classes.

Expected result pattern:

| Strategy | Expected behavior |
| --- | --- |
| uniform | Stronger performance on dominant classes, weaker rare-class IoU |
| class_balanced | Higher rare-class IoU and usually higher mean IoU |

## Deliverables

- `remote_sensing_partial_ce.py`: full implementation of dataset loading, point-label simulation, partial cross entropy, U-Net, training, and evaluation.
- `README.md`: setup and run instructions.
- `technical_report.md`: method and experiment design.
