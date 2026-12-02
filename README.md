# FMA

Python scripts for the FMA paper experiments on white-box robustness of ImageNet image classifiers. The repository includes FMA, five untargeted baselines, and three image-quality metrics.

| Directory | Contents |
| --- | --- |
| [attacks/](attacks/) | FMA, with one model and one parameter combination per run |
| [baselines/](baselines/) | FGSM, FSA, PGD, AutoAttack, and Sigma-Zero |
| [evaluation/](evaluation/) | PSNR, SSIM, and LPIPS for pairs of original and generated images |
| [docs/](docs/) | Experiment configuration, data preparation, and model checkpoint details |

## Setup

The recorded environment uses Python 3.11.16, PyTorch 2.13.0+cu126, and torchvision 0.28.0+cu126. In a separate environment, use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to install compatible PyTorch and torchvision builds. To match the recorded CUDA environment, use the corresponding wheels from the original environment or the official index if available. Then install the remaining dependencies from the repository root.

```powershell
python -m pip install -r requirements.txt
```

The scripts select CUDA when available. Use the same package builds and device settings as the original run when reproducing a reported result.

## Run an FMA experiment

1. Obtain [original images and a class-index file](docs/DATA.md) and the [checkpoint for your model](docs/MODEL_WEIGHTS.md).
2. Open [attacks/FMA.py](attacks/FMA.py) and replace each `……` placeholder with a local path. The default constructor is AlexNet with 1,000 ImageNet classes. For another model, update the torchvision import, `model_current`, and `weights_path` together.
3. For the recommended AlexNet experiment, set `fft_radius = 25` and `high_freq_ratio = 0.20`. Set a separate output directory for each model and parameter combination.
4. Run the script from the repository root.

```powershell
python attacks/FMA.py
```

FMA saves generated images and prints the rate at which the model prediction changes relative to the original images. See [the experiment guide](docs/EXPERIMENTS.md) for the full parameter grids, baseline entry points, and image-quality evaluation instructions.

## Research materials

The data, checkpoints, and generated images are stored separately. See the [data guide](docs/DATA.md) and [checkpoint guide](docs/MODEL_WEIGHTS.md) for the expected inputs. For baseline citations, use the original papers for the methods you report.
