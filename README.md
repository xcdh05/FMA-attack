# FMA

Python scripts for the FMA paper evaluation of top-1 prediction changes on the NIPS 2017 competition DEV set. The repository includes FMA, five untargeted baselines, and three image-quality metrics.

| Directory | Contents |
| --- | --- |
| [attacks/](attacks/) | FMA, with one model and one parameter combination per run |
| [baselines/](baselines/) | FGSM, FSA, PGD, AutoAttack, and Sigma-Zero |
| [evaluation/](evaluation/) | PSNR, SSIM, and LPIPS for pairs of original and generated images |
| [docs/](docs/) | Experiment configuration, data preparation, and model checkpoint details |
| [results/](results/) | Supplementary article data omitted from the paper because of page limits: [AlexNet](results/AlexNet.xlsx), [MobileNetV2](results/MobileNetV2.xlsx), and [ViT-B/32](results/ViT-B32.xlsx) results |

## Setup

The experiments used Python 3.11.16, PyTorch 2.13.0+cu126, and torchvision 0.28.0+cu126 in an isolated Python environment. The matching PyTorch builds were installed with the commands below.

### CUDA 12.6
```powershell
python -m pip install torch==2.13.0+cu126 torchvision==0.28.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```

### CPU
```powershell
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
```

The other dependencies were installed from the repository root with:

```powershell
python -m pip install -r requirements.txt
```

The scripts use CUDA when available and fall back to CPU.

## FMA Experiment

The evaluation used the 1,000-image DEV set and official torchvision checkpoints described in [data preparation](docs/DATA.md) and [model checkpoints](docs/MODEL_WEIGHTS.md). FMA was evaluated at 224 × 224 RGB resolution. The selected CNN configuration was `fft_radius = 25` and `high_freq_ratio = 0.20`. The selected ViT configuration used radius 25 and support fraction 0.55. The full parameter grids and selection procedure are in the [experiment guide](docs/EXPERIMENTS.md).

For an FMA run, the image directory, output directory, checkpoint, and class-index JSON path were set in [FMA.py](attacks/FMA.py). Runs were launched from the repository root:

```powershell
python attacks/FMA.py
```

FMA saves 224 × 224 RGB images and reports the rate at which the model's top-1 prediction changes relative to the clean input. See [the experiment guide](docs/EXPERIMENTS.md) for the full parameter grids, baseline settings, and image-quality evaluation protocol.

## Research materials

The data, checkpoints, generated images, and supplementary result workbooks are stored in their respective directories. Dataset, checkpoint, and method references are listed in [DATA.md](docs/DATA.md), [MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md), and [REFERENCES.md](docs/REFERENCES.md). Repository citation metadata is in [CITATION.cff](CITATION.cff).
