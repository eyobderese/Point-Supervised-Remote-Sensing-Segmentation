# Partial Cross Entropy for Remote Sensing Segmentation

This repository implements the technical assessment:

1. Partial cross entropy loss for sparse point labels.
2. Simulated point-label sampling from dense remote-sensing segmentation masks.
3. A small U-Net segmentation pipeline using the partial loss.
4. A technical report with method and experiment design.

The implementation is in `remote_sensing_partial_ce.py`.

## Dataset

Use any remote-sensing semantic segmentation dataset with RGB images and dense mask annotations, for example:

- DeepGlobe Land Cover Classification / Satellite Image Understanding Challenge.
- LoveDA remote-sensing land-cover semantic segmentation dataset.

Expected directory layout:

```text
data_root/
  train/
    images/
      xxx.png
    masks/
      xxx.png
  val/
    images/
      yyy.png
    masks/
      yyy.png
```

Mask pixels should contain class ids from `0` to `num_classes - 1`. If masks are RGB color maps, add a conversion step before training or adapt `RemoteSensingSegmentationDataset._load_mask`.

## Run

Synthetic smoke test, useful when no dataset is present:

```bash
python3 remote_sensing_partial_ce.py --synthetic --epochs 3 --num-classes 4 --points-per-class 20
```

Train on a real dataset:

```bash
python3 remote_sensing_partial_ce.py \
  --data-root /path/to/data_root \
  --epochs 50 \
  --num-classes 7 \
  --points-per-class 50 \
  --batch-size 4
```

Experiment with point-label density:

```bash
python3 remote_sensing_partial_ce.py --synthetic --epochs 3 --points-per-class 5
python3 remote_sensing_partial_ce.py --synthetic --epochs 3 --points-per-class 20
python3 remote_sensing_partial_ce.py --synthetic --epochs 3 --points-per-class 80
```

Experiment with point-label sampling:

```bash
python3 remote_sensing_partial_ce.py --synthetic --sampling-strategy uniform
python3 remote_sensing_partial_ce.py --synthetic --sampling-strategy class_balanced
```

## Outputs

The script prints train loss, validation mean IoU, per-class IoU, and pixel accuracy.
