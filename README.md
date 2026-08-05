# CGCNN-MOF-Transfer

**High-Throughput Prediction of Gas Adsorption Performance of MOFs via Data-Efficient CGCNN Transfer Learning**

Enjie Wang, Haoqiao Wang, Jichen Wei, Wen Shi\*

School of Materials Science and Engineering, Sun Yat-sen University, Guangzhou 510275, China

\*Corresponding author: Wen Shi

---

## Overview

This repository provides the code for predicting gas adsorption performance of metal-organic frameworks (MOFs) using a data-efficient **inductive transfer learning** strategy built on the Crystal Graph Convolutional Neural Networks (CGCNN).

The model is **decoupled into a feature extractor (convolution + pooling layers) and a prediction head (MLP)**. Knowledge learned from a large H₂ adsorption dataset (source domain) is transferred to a smaller CH₄ adsorption dataset (target domain) via a **differential learning rate** strategy: the feature extractor is fine-tuned with a smaller learning rate (10⁻⁴) while the prediction head is trained with a larger learning rate (10⁻³).

> This code is built upon the original CGCNN by Xie & Grossman (*Phys. Rev. Lett.* 120, 145301, 2018).

## Method

| Item | Description |
|---|---|
| Backbone | CGCNN (convolution layers → pooling → fully-connected MLP head) |
| Source domain | H₂ adsorption, 65,271 MOFs (CoRE MOF 2019, NW, ToBaCCo, UO) |
| Target domain | CH₄ adsorption, 5,896 MOFs (CoRE MOF 2019) |
| Transfer strategy | Inductive transfer learning with **differential learning rates** |
| Learning rates | Feature extractor η = 1×10⁻⁴; Prediction head η = 1×10⁻³ |
| Loss / Optimizer | MSE / SGD (momentum 0.9) |
| Structural descriptors | density, GSA, VSA, VF, PV, LCD, PLD |

### Key results

| Task | R² | MAE | RMSE |
|---|---|---|---|
| H₂ (source, from scratch) | 0.941 | 0.442 wt.% | — |
| CH₄ (target, from scratch) | — | 1.633 | 2.169 |
| CH₄ (target, **transfer**) | 0.827 | 0.852 | 1.144 |

## Repository structure

```
cgcnn-mof-transfer/
├── README.md                  # This file
├── REPRODUCIBILITY.md         # Training metadata (seed, splits, hyperparameters)
├── requirements.txt           # Pinned Python dependencies
├── LICENSE                    # MIT license
├── main.py                    # Training / transfer-learning entry point
├── predict.py                 # Prediction entry point
├── test_pipeline.py           # Verification script (run after installation)
├── cgcnn/                     # Core CGCNN package
│   ├── __init__.py
│   ├── data.py                # CIF data loader (CIFData, collate_pool, ...)
│   └── model.py               # CrystalGraphConvNet (feature extractor + MLP head)
├── data/
│   ├── sample-mof/            # H₂ sample data for testing (8 structures)
│   │   ├── atom_init.json     # Element initialization vectors
│   │   ├── id_prop.csv        # CIF id, target property (H₂ uptake, wt.%)
│   │   └── *.cif              # Crystal structure files
│   └── sample-ch4/            # CH₄ sample data for testing (same 8 structures)
│       ├── atom_init.json
│       ├── id_prop.csv        # CH₄ uptake targets (functional testing only, not for accuracy evaluation)
│       └── *.cif
├── models/                    # Pre-trained model checkpoints
│   ├── h2_pretrained_model.pth.tar  # H₂ source-domain model (transfer learning starting point)
│   └── ch4_transfer_model.pth.tar   # CH₄ model after H₂→CH₄ transfer learning
└── topology_enrichment_analysis/  # Topology enrichment factor analysis
    ├── 1_percent_topology_enrichment_h2.ipynb
    ├── merged_mof_data_all_features.csv      # Merged structural + topology features
    └── Topology_3_P_Values_Analysis.xlsx     # Topology enrichment p-value analysis
```

> **Note on data:** Due to the large size of the full datasets (65,271 + 5,896 MOF structures), only a small sample (8 structures) is included here for testing the pipeline. The complete datasets will be made available via a public data repository (see *Data availability* below).

## Requirements

**Core dependencies** (model training & prediction):

- Python 3.10
- PyTorch 2.6.0 (with CUDA support recommended)
- pymatgen
- scikit-learn
- numpy
- pandas

**Optional dependencies** (topology & coordination number analysis, see *Topology and coordination number analysis* section):

- `tqdm` — progress bar for batch CIF processing
- [`mofid`](https://github.com/snurr-group/mofid) + OpenBabel — MOF topology identification (requires C++ compilation)

See [`requirements.txt`](requirements.txt) for pinned versions. See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full training metadata (random seed, data split ratios, hyperparameters).

## Installation

```bash
git clone https://github.com/<your-org>/cgcnn-mof-transfer.git
cd cgcnn-mof-transfer
pip install -r requirements.txt
```

> **PyTorch with CUDA:** If you need GPU support, install PyTorch separately with the appropriate CUDA version for your system. See [PyTorch's official installation guide](https://pytorch.org/get-started/locally/).

## Verification

After installation, run the pipeline verification script to confirm that the code, model checkpoints, and sample data work correctly:

```bash
python test_pipeline.py
```

This script verifies:

1. **Environment imports** — PyTorch, pymatgen, scikit-learn, CGCNN modules
2. **H₂ model prediction** — Loads `h2_pretrained_model.pth.tar`, runs prediction on `data/sample-mof/` (8 structures), reports per-structure predictions and MAE
3. **CH₄ model prediction** — Loads `ch4_transfer_model.pth.tar`, runs prediction on `data/sample-ch4/`
4. **Training pipeline** — Runs one full training step (forward + backward + optimizer update) on CPU
5. **Transfer learning setup** — Loads H₂ pretrained weights with `strict=False`, builds differential learning rate optimizer (2 param groups), runs one transfer learning step

> **Note on sample data:** The `data/sample-ch4/` directory reuses the same 8 CIF structures as `sample-mof/` but with CH₄ uptake targets. Both `sample-mof/` and `sample-ch4/` are intended **for functional verification of the pipeline only**, not for evaluating model accuracy. In particular, the predictions on `sample-ch4/` do **not** represent the model's performance on the full CH₄ test set — on the full CH₄ test set the transfer-learned model achieves MAE = 0.852 wt.% (see *Key results* above). The H₂ sample targets are real values from the source dataset.

## Usage

### 1. Train from scratch (e.g., H₂ source domain pre-training)

```bash
python main.py data/sample-mof --task regression --epochs 125 --batch-size 256 \
    --lr 0.001 --optim SGD --atom-fea-len 64 --h-fea-len 128 --n-conv 4 --n-h 3 \
    --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15
```

This produces `model_best.pth.tar` (best validation model) and `checkpoint.pth.tar` (latest checkpoint).

### 2. Transfer learning (e.g., H₂ → CH₄)

Use `--pretrained-model` to load the source-domain (H₂) weights. The feature extractor is fine-tuned at 0.1× the head learning rate automatically (differential learning rate):

```bash
python main.py data/<target-domain-data> --task regression --epochs 150 --batch-size 256 \
    --lr 0.001 --optim SGD --pretrained-model models/h2_pretrained_model.pth.tar \
    --atom-fea-len 64 --h-fea-len 128 --n-conv 4 --n-h 3 \
    --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1
```

### 3. Prediction

Predict using the provided CH₄ transfer-learned model:

```bash
python predict.py models/ch4_transfer_model.pth.tar data/<data-dir>
```

Results are written to `test_results.csv` (columns: cif_id, target, prediction).

## Pre-trained models

Two model checkpoints are provided in `models/`:

| File | Description |
|---|---|
| `h2_pretrained_model.pth.tar` | H₂ source-domain model (pre-trained on 65,271 MOFs; used as `--pretrained-model` for transfer learning) |
| `ch4_transfer_model.pth.tar` | CH₄ model after H₂→CH₄ transfer learning (the main result of this work) |

> Both models use the same architecture: CrystalGraphConvNet with `atom_fea_len=64`, `h_fea_len=128`, `n_conv=4`, `n_h=3`. Total parameters: 137,545.

## Data format

Each dataset directory must follow this structure (see `data/sample-mof/` for an example):

```
<data-dir>/
├── id_prop.csv      # two columns: <cif_id>,<target_value>
├── atom_init.json   # element number → feature vector
└── <cif_id>.cif     # one CIF per structure
```

## Topology and coordination number analysis

Beyond the CGCNN model, the manuscript reports supplementary structural analyses on MOF topology and metal coordination numbers. These analyses are **not part of the core model pipeline**; the methodology is summarised here for reproducibility.

### Coordination number

Metal coordination numbers (CN) were calculated from CIF structures using `pymatgen.analysis.local_env.CrystalNN`, a crystallographic nearest-neighbour algorithm. For each MOF the average (`avg_metal_cn`) and maximum (`max_metal_cn`) metal CN were recorded. CN is an intrinsic structural property, independent of the adsorbed gas, so the same script handles both H₂ and CH₄ datasets via a command-line argument.

```bash
# Usage: python extract_coordination_number.py <cif_folder> <output_csv> [id_prop_csv] [max_cores]
python extract_coordination_number.py ./hmof  mof_analysis_final_h2.csv
python extract_coordination_number.py ./ch4-1 mof_analysis_final_ch4.csv
```

### Topology identification

MOF topology (e.g. *pcu*, *nbo*, *fcu*) was identified using [MOFid](https://github.com/snurr-group/mofid), which deconstructs a MOF into building units and determines the underlying net via Systre. MOFid requires OpenBabel as a C++ dependency. Topology metrics extracted include the number of topology nodes, edges, and average node connectivity.

### Topology enrichment factor analysis

The `topology_enrichment_analysis/` folder contains the notebook and data for the Top-1% topology enrichment analysis described in the manuscript. This analysis compares the global topology distribution of all MOFs against the Top-1% high-performing candidates to identify topologies that are statistically enriched in high-performers (via p-value testing).

| File | Description |
|---|---|
| `1_percent_topology_enrichment_h2.ipynb` | Topology enrichment factor analysis for the H₂ dataset |
| `merged_mof_data_all_features.csv` | Merged structural descriptors + topology + CN features (used as input) |
| `Topology_3_P_Values_Analysis.xlsx` | Topology enrichment p-value results |

> **Note:** The coordination number and topology extraction scripts (using pymatgen CrystalNN and MOFid) are straightforward data-processing utilities rather than core contributions of this work. They are described here for methodological transparency. Interested readers can reimplement them following the usage examples above; the required dependencies are `pymatgen` (for CN) and `mofid` + OpenBabel (for topology).

## Data availability

The full H₂ (65,271 MOFs) and CH₄ (5,896 MOFs) datasets, together with the pre-trained H₂ model weights, will be deposited in a public repository (Zenodo/Figshare) and the DOI provided here upon acceptance.

MOF structure sources:
- CoRE MOF 2019 database
- NW Chem database
- ToBaCCo generated structures
- UO database
- CH₄ adsorption data from the literature (see manuscript references)

## Citation

If you use this code, please cite both this work and the original CGCNN:

```bibtex
@article{wang2026mof,
  title   = {High-Throughput Prediction of Gas Adsorption Performance of MOFs
             via Data-Efficient CGCNN Transfer Learning},
  author  = {Wang, Enjie and Wang, Haoqiao and Wei, Jichen and Shi, Wen},
  journal = {Digital Discovery},
  year    = {2026},
  note    = {Manuscript under review}
}

@article{xie2018cgcnn,
  title   = {Crystal Graph Convolutional Neural Networks for an Accurate and
             Interpretable Prediction of Material Properties},
  author  = {Xie, Tian and Grossman, Jeffrey C.},
  journal = {Physical Review Letters},
  volume  = {120},
  pages   = {145301},
  year    = {2018}
}
```

## Acknowledgments

This work was supported by the National Natural Science Foundation of China (No. 22573120), the Guangdong Provincial Department of Science and Technology (No. 2023QN10C518), and the Fundamental Research Funds for the Central Universities, Sun Yat-sen University (No. 24xkjc003). We thank Xie & Grossman for releasing the original CGCNN code.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE). It is derived from the CGCNN project (https://github.com/txie-93/cgcnn) by Tian Xie and Jeffrey C. Grossman, also released under the MIT License.
