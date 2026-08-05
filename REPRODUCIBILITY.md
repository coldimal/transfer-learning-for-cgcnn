# Reproducibility

This document records all training metadata required to reproduce the results reported in the manuscript.

---

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 |
| Python | 3.10 |
| PyTorch | 2.6.0 (CUDA 12.4) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| CUDA | 12.4 |

See [`requirements.txt`](requirements.txt) for the full list of pinned dependencies.

---

## Model architecture

All models use the same `CrystalGraphConvNet` architecture:

| Parameter | Value |
|---|---|
| `atom_fea_len` | 64 |
| `n_conv` | 4 |
| `h_fea_len` | 128 |
| `n_h` | 3 (conv_to_fc + 2 hidden FC layers) |
| Total parameters | 137,545 |
| Pooling | Mean pooling over atoms in each crystal |

### Graph construction parameters (`cgcnn/data.py`)

| Parameter | Value | Description |
|---|---|---|
| `max_num_nbr` | 12 | Maximum number of neighbors per atom |
| `radius` | 8 Å | Cutoff radius for neighbor search |
| `dmin` | 0 | Minimum distance for Gaussian expansion |
| `dmax` | 8 | Maximum distance (= radius) |
| `step` | 0.2 | Gaussian distance expansion step |
| `random_seed` | 123 | Seed for train/val/test split |

The Gaussian distance expansion produces `nbr_fea_len = (dmax - dmin) / step + 1 = 41` features per neighbor.

---

## H₂ source-domain pre-training

| Parameter | Value |
|---|---|
| Dataset | 65,271 MOFs (CoRE MOF 2019, NW, ToBaCCo, UO) |
| Data path | `data/hmof` |
| Task | Regression (H₂ uptake, wt.%) |
| Epochs | 125 |
| Batch size | 256 |
| Optimizer | SGD (momentum=0.9, weight_decay=0) |
| Learning rate | 0.001 |
| LR scheduler | MultiStepLR (milestones=[100], gamma=0.1) |
| Loss | MSE |
| Train / Val / Test split | 0.7 / 0.15 / 0.15 |
| Random seed | 123 |
| Normalizer mean | 7.6187 |
| Normalizer std | 3.2803 |
| Best epoch | 113 |
| Best validation MAE | 0.4742 wt.% |
| Test MAE (reported in paper) | 0.442 wt.% |
| Test R² (reported in paper) | 0.941 |

### Command to reproduce

```bash
python main.py data/hmof --task regression --epochs 125 --batch-size 256 \
    --lr 0.001 --optim SGD --atom-fea-len 64 --h-fea-len 128 --n-conv 4 --n-h 3 \
    --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 \
    --lr-milestones 100
```

---

## CH₄ target-domain transfer learning

| Parameter | Value |
|---|---|
| Dataset | 5,896 MOFs (CoRE MOF 2019) |
| Data path | `data/ch4-1` |
| Task | Regression (CH₄ uptake, wt.%) |
| Epochs | 150 |
| Batch size | 256 |
| Optimizer | SGD (momentum=0.9, weight_decay=0) |
| Pretrained model | `h2_pretrained_model.pth.tar` (H₂ source-domain weights) |
| Loss | MSE |
| Train / Val / Test split | 0.8 / 0.1 / 0.1 |
| Random seed | 123 |
| Normalizer mean | 4.3723 |
| Normalizer std | 2.7745 |
| Best epoch | 147 |
| Best validation MAE | 0.9026 wt.% |
| Test MAE (reported in paper) | 0.852 wt.% |
| Test R² (reported in paper) | 0.827 |
| Test RMSE (reported in paper) | 1.144 |

### Differential learning rate

The feature extractor (embedding + convolution layers) and prediction head (fully-connected layers) are assigned different learning rates:

| Parameter group | Layers | Learning rate | # Parameters |
|---|---|---|---|
| Encoder | `embedding`, `convs` | 1×10⁻⁴ | 26 |
| Head | `conv_to_fc`, `fcs`, `fc_out` | 1×10⁻³ | 8 |

The encoder LR is 0.1× the head LR. Both are decayed by 0.1 at epoch 100 (MultiStepLR).

### Command to reproduce

```bash
python main.py data/ch4-1 --task regression --epochs 150 --batch-size 256 \
    --lr 0.001 --optim SGD --pretrained-model models/h2_pretrained_model.pth.tar \
    --atom-fea-len 64 --h-fea-len 128 --n-conv 4 --n-h 3 \
    --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \
    --lr-milestones 100
```

---

## Prediction

To predict using the provided transfer-learned CH₄ model:

```bash
python predict.py models/ch4_transfer_model.pth.tar data/<data-dir>
```

The script loads the model architecture and weights from the checkpoint, runs inference on all CIF files in `<data-dir>`, and writes results to `test_results.csv` (columns: `cif_id`, `target`, `prediction`).

---

## Checkpoint format

Each `.pth.tar` checkpoint contains the following keys:

| Key | Content |
|---|---|
| `epoch` | Epoch at which the best model was saved |
| `state_dict` | Model weights (58 tensors, 137,545 parameters) |
| `best_mae_error` | Best validation MAE achieved during training |
| `optimizer` | Optimizer state (for resuming training) |
| `normalizer` | Target value normalizer (`mean` and `std`) |
| `args` | All command-line arguments used for training |
