More results and pretrained checkpoint are coming soon. 
This source tree contains only the 3DPW experiment:

- `baseline_3dpw_new_arch/train_rc.py`: 3DPW with RC (Relative Coordinates).
- `baseline_3dpw_new_arch/train_no_rc.py`: 3DPW without RC.
- `models_dual_inter_traj_new_arch/`: Shared model implementation.

Code for other benchmarks is not included.

**Note:** Upon paper acceptance, we will release the complete codebase for all datasets.

---

## Environment Setup

Install dependencies:

```bash
pip install -r requirements.txt
```
---

## Hardware Requirements

We use a single **NVIDIA RTX 3090 GPU** (24GB VRAM) with 32GB system RAM. To fully reproduce our results, we recommend using the same hardware configuration.

---

## Data Preparation

### 3DPW Dataset Files

**Download the 3DPW dataset from the official website:**  

After downloading, extract and organize the files following the structure below.

### Required Data Structure

Due to size limitations, the dataset is not included in this repository. Please:
1. **Download** the 3DPW dataset from the official source
2. **Place** the data files in the following structure:

```
data/
└── 3dpw/                # 3DPW dataset directory (use test split for training)
    └── sequenceFiles/
        └── test/                   # Contains test sequence files
            ├── downtown_arguing_00.pkl
            ├── downtown_bar_00.pkl
            └── ...
```
##  Run Experiments

### Training with RC (Relative Coordinates)

```bash
python src/run_experiment.py \
  baseline_3dpw_new_arch.train_rc \
  --data-root /path/to/data \
  --test-tensor /path/to/data/3dpw_test.pt \
  --device cuda:0 \
  --exp-name 3dpw_rc \
  --batch_size 64 \
  --seed 888
```

### Training without RC

```bash
python src/run_experiment.py \
  baseline_3dpw_new_arch.train_no_rc \
  --data-root /path/to/data \
  --test-tensor /path/to/data/3dpw_test.pt \
  --device cuda:0 \
  --exp-name 3dpw_no_rc \
  --batch_size 64 \
  --seed 800
```

### Resume from Checkpoint

```bash
python src/run_experiment.py \
  baseline_3dpw_new_arch.train_rc \
  --data-root /path/to/data \
  --test-tensor /path/to/data/3dpw_test.pt \
  --ckpt exprs/3dpw_rc/snapshot/latest.ckpt \
  --device cuda:0
```

---

## Evaluation Metrics

The code reports the following metrics aligned with the 3DPW benchmark:

- **MPJPE**: Mean Per-Joint Position Error (mm) at horizons [7, 14] frames  
  **Note:** The codebase uses a mix of 0-based and 1-based frame indexing. To ensure consistency, we have standardized all frame indices in the paper's supplementary tables to use 0-based indexing (where the first frame is 0). Under this convention, the code's horizons [7, 14] correspond to frames 6 and 13 in the supplementary tables.
- **VIM**: Visibility-Ignored Metric at frames [1, 3, 7, 9, 13]
- **JPE**: Joint Position Error at final frames
- **APE**: Aligned Pose Error (root-relative)
- **FDE**: Final Displacement Error (root joint only)

Metrics are computed every `--save_every` iterations (default: 100).

---
---
## Cite

This repository contains the official implementation of Residual Flow Matching with Dynamic Cross‑Interaction for 3D Multi‑Person Motion Prediction.
If you find our code helpful for your research, please cite our paper:
```
@misc{wei2026residualflowmatchingdynamic,
      title={Residual Flow Matching with Dynamic Cross-Interaction for 3D Multi-Person Motion Prediction}, 
      author={Wei Wei and Yinyuan Zhao and Ruixuan Yu},
      year={2026},
      eprint={2608.03379},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.03379}, 
}
```
