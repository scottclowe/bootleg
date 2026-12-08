# Bootleg: Self-Distillation of Masked Hidden Layers for Self-Supervised Learning

**Paper:** [Self-Distillation of Hidden Layers for Masked Self-Supervised Representation Learning](https://arxiv.org/abs/2603.15553) (arXiv:2603.15553)

This repository contains the official PyTorch implementation of **Bootleg**, a self-supervised learning method that bridges generative (MAE) and predictive (I-JEPA) paradigms by predicting representations from multiple hidden layers of a teacher network.

## Method

Bootleg learns representations by tasking the model with predicting continuous latent representations from multiple *hidden layers* of an EMA teacher network, rather than just pixels (MAE) or the final layer (I-JEPA). This hierarchical objective forces the model to capture features at varying levels of abstraction simultaneously.

<!-- Method diagram: see figures/diagram10.pdf -->

### Key Innovation

The core mechanism is **hidden self-distillation**: given visible patches, the student-encoder creates embeddings that the predictor uses to forecast missing representations at masked locations across multiple depths of the teacher network.

- **Targets**: Outputs from every 4th transformer block (e.g., blocks 1, 4, 8, 12 for ViT-B/16)
- **Masking**: Block-structured masking with 4 rectangular regions (similar to I-JEPA)
- **Architecture**: ViT encoder with CLS + 4 register tokens, ViT predictor with 4 register tokens
- **Teacher**: Exponential moving average (EMA) of the student encoder

### Why Hidden Targets?

1. **Multi-scale grounding**: Early layers provide stimulus-driven, spatially detailed targets; deep layers provide abstract, semantic targets. This prevents degenerate feedback loops inherent in final-layer-only self-distillation.

2. **Information bottleneck**: With multiple target layers, the predictor must reconstruct more information from a compressed encoder output, forcing richer representations.

3. **Stability**: Hidden targets are less susceptible to training collapse than final-layer-only targets, while being more semantically meaningful than pixel targets.

## Results

Bootleg significantly outperforms single-view masked SSL methods on both classification and dense prediction tasks:

| Architecture | Method | Epochs | IN-1k Patch | IN-1k X-Blk | ADE20K Lin | ADE20K Blk |
|--------------|--------|--------|-------------|-------------|------------|------------|
| ViT-S/16 | MAE | 800 | 47.0 | 66.3 | 14.1 | 28.7 |
| | I-JEPA | 300 | 53.6 | 62.4 | 12.7 | 22.4 |
| | **Bootleg** | 600 | **67.4** | **74.6** | **25.4** | **33.7** |
| ViT-B/16 | MAE | 1600 | 66.1 | 77.1 | 24.7 | 35.8 |
| | I-JEPA | 300 | 68.0 | 73.6 | 19.9 | 29.3 |
| | **Bootleg** | 600 | **74.8** | **80.0** | **29.9** | **39.0** |
| ViT-L/16 | MAE | 1600 | 73.0 | 81.3 | 28.8 | 40.9 |
| | I-JEPA | 300 | 71.9 | 76.1 | 25.1 | 31.7 |
| | **Bootleg** | 300 | **78.1** | **82.5** | **34.2** | 41.2 |

*Frozen probe top-1 accuracy (%) on ImageNet-1k and mean-IoU (%) on ADE20K semantic segmentation.*

## Code Structure

```
.
├── configs/                  # Experiment config files (YAML)
│   ├── pretrain/            # Pretraining configs for ViT-S/B/L
│   └── evals/               # Evaluation configs (probes, fine-tuning, segmentation)
├── src/                     # Core package
│   ├── train.py             # Main training loop with EMA teacher-student
│   ├── helper.py            # Model/optimizer initialization, checkpoint loading
│   ├── transforms.py        # Data transforms
│   ├── datasets/            # Dataset loaders
│   ├── models/              # ViT encoder and predictor architectures
│   ├── masks/               # Masking strategies (multiblock, random)
│   └── utils/               # Distributed training, logging utilities
├── evals/                   # Evaluation scripts
│   ├── main.py              # Local evaluation entry point
│   ├── main_distributed.py  # SLURM distributed evaluation
│   └── */                   # Eval modules (probe, fine-tune, segmentation, robustness)
├── main.py                  # Local pretraining entry point
└── main_distributed.py      # SLURM distributed pretraining entry point
```

## Getting Started

### Requirements

- Python 3.10+
- PyTorch 2.0+
- torchvision
- timm
- einops
- submitit (for SLURM)
- wandb (optional, for logging)

### Datasets

Every config assumes datasets live under `~/datasets/` (`data.root_path: ~/datasets/`), one directory per dataset, e.g. `~/datasets/imagenet/`.
You do not need to store the data in your home directory: keep it wherever suits your system (a shared project space, a scratch disk) and symlink it into place.

```bash
mkdir -p ~/datasets
ln -s /path/to/shared/imagenet ~/datasets/imagenet
```

This keeps the configs identical across machines; only the symlinks differ.
To use another location without symlinks, change `data.root_path` in the config.

### Configs

Experiments are defined by YAML files under `configs/`:

- `configs/pretrain/bootleg/`: Bootleg ViT-S/B/L/H, 600 epochs (the main models).
- `configs/pretrain/ijepa/`: I-JEPA baselines trained with the same recipe.
- `configs/pretrain/ablations/`: ablation studies (ViT-S), one directory per study:
  - `bootleg/{training-length,targets,masking,ema,optimizer,batch-size,predictor,vjepa21,seeds}/`, each a delta on `bootleg/in1k_vits16_bootleg_ep300.yaml`;
  - `bootleg-final-layer-only/`: the same sweeps with only the final block as target;
  - `bootleg-to-ijepa/`, `bootleg-to-data2vec/`: Bootleg with one component swapped for the other method's;
  - `ijepa/`, `data2vec/`, `crossmae/`: the other methods with Bootleg components added.
- `configs/pretrain/ijepa-original/`: the configs shipped with the original I-JEPA release.
- `configs/evals/<eval_name>/`: evaluation configs, one directory per eval module (mirroring `evals/<eval_name>/`). The config filename (without extension) is used as the run tag.

Pretrained weights are not yet available for download; they will be released soon.

### Pretraining

**Local training:**
```bash
python main.py \
  --fname configs/pretrain/bootleg/in1k_vits16_bootleg_ep600.yaml \
  --devices cuda:0 cuda:1
```

**Distributed training on SLURM:**
```bash
python main_distributed.py \
  --fname configs/pretrain/bootleg/in1k_vitb16_bootleg_ep600.yaml \
  --folder slogs \
  --partition $PARTITION \
  --nodes 2 --tasks-per-node 8 \
  --time 1000
```

### Evaluation

**Frozen probes on ImageNet-1k:**
```bash
python evals/main.py \
  --fname configs/evals/image_classification_frozen/probe-lrs3-cs30_base-aug_rfn.yaml \
  --devices cuda:0 \
  --pretrained-checkpoint path/to/checkpoint.pth.tar
```

**Semantic segmentation on ADE20K (linear probe):**
```bash
python evals/main.py \
  --fname configs/evals/semantic_segmentation_frozen/sem-seg-probe_truelin_mms_im224_lr3e-4_3e-1_ep128.yaml \
  --devices cuda:0 \
  --pretrained-checkpoint path/to/checkpoint.pth.tar
```

**Robustness evaluation (ImageNet-V2, R, Sketch, A, C):**
```bash
python evals/main.py \
  --fname configs/evals/robustness_eval/robustness_in1k.yaml \
  --devices cuda:0 \
  --pretrained-checkpoint path/to/probe-latest.pth.tar
```

## Relation to I-JEPA

This codebase is an extended fork of the [official I-JEPA implementation](https://github.com/facebookresearch/ijepa) from Meta. Key additions include:

- Multi-layer hidden self-distillation targets
- CLS and register tokens in encoder and predictor
- Improved masking strategy with bug fixes
- Comprehensive evaluation suite (probes, fine-tuning, segmentation, robustness)
- Hyperparameter sweep infrastructure

## Citation

If you find this repository useful, please consider citing:

```bibtex
@article{Lowe2026_Bootleg,
  title={Self-Distillation of Hidden Layers for Masked Self-Supervised Representation Learning},
  author={Lowe, Scott C. and Fuller, Anthony and Oore, Sageev and Shelhamer, Evan and Taylor, Graham W.},
  journal={arXiv preprint arXiv:2603.15553},
  year={2026},
  eprint={2603.15553},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  doi={10.48550/arxiv.2603.15553}
}
```

For the original I-JEPA paper:

```bibtex
@inproceedings{assran2023ijepa,
  title={Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture},
  author={Assran, Mahmoud and Duval, Quentin and Misra, Ishan and Bojanowski, Piotr and Vincent, Pascal and Rabbat, Michael and LeCun, Yann and Ballas, Nicolas},
  booktitle={CVPR},
  year={2023}
}
```

## License

This code is released under the [CC BY-NC 4.0](./LICENSE) license (non-commercial use only).

The codebase began as a fork of Meta's [I-JEPA](https://github.com/facebookresearch/ijepa), which is itself CC BY-NC 4.0, and parts of the evaluation code derive from other open-source projects.
See [NOTICE](./NOTICE) for copyright and third-party attributions.
