# FMA

Research code for evaluating the Fourier-Masked Attack (FMA) and five untargeted baselines on the 1,000-image NIPS 2017 competition DEV set. The repository also includes scripts for PSNR, SSIM, and LPIPS evaluation.

| Directory | Contents |
| --- | --- |
| [attacks/](attacks/) | FMA generation script; one model and one mask configuration per run |
| [baselines/](baselines/) | FGSM, FSA, PGD, AutoAttack, and Sigma-Zero |
| [evaluation/](evaluation/) | PSNR, SSIM, and LPIPS scripts for clean/output image pairs |
| [docs/](docs/) | Dataset preparation, model checkpoints, complete experiment settings, and references |
| [results/](results/) | Supplementary FMA grid workbooks for AlexNet, MobileNetV2, and ViT-B/32 |

## Environment setup

The experiments used Python 3.11.16, PyTorch 2.13.0, and torchvision 0.28.0. Install the PyTorch build that matches your machine, then install the remaining dependencies from the repository root.

CUDA 12.6 example (PowerShell):

```powershell
python -m pip install torch==2.13.0+cu126 torchvision==0.28.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

CPU example:

```powershell
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Scripts use CUDA when available and otherwise run on CPU.

## Quick start: selected AlexNet FMA configuration

This example runs the paper-selected CNN configuration on all 1,000 DEV images. Prepare the data and checkpoint as described in [DATA.md](docs/DATA.md) and [MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md):

```text
C:\FMA-data\DEV-224\                 # 1,000 clean RGB images, 224 x 224
C:\FMA-data\class_index.json
C:\FMA-checkpoints\alexnet-owt-7be5be79.pth
```

Open [attacks/FMA.py](attacks/FMA.py) and set the run configuration as follows (replace paths with your local paths):

```python
fft_radius = 25
high_freq_ratio = 0.20
iteration_step_size = 0.001
max_num_iterative = 200
model_current = alexnet

folder_path = r"C:\FMA-data\DEV-224"
save_path_for_adversarial_samples = r"C:\FMA-output\fma_alexnet_r25_q0.20"
weights_path = r"C:\FMA-checkpoints\alexnet-owt-7be5be79.pth"
json_absolute_path = r"C:\FMA-data\class_index.json"
```

Run from the repository root:

```powershell
python attacks/FMA.py
```

The script writes one 224 x 224 RGB PNG per input image to `C:\FMA-output\fma_alexnet_r25_q0.20` and prints the total image count, successful prediction changes, and ASR. ASR is the percentage of saved outputs whose model top-1 prediction differs from that model's prediction on the corresponding clean input. With the paper's full DEV set, the denominator should be 1,000.

### Compute PSNR, SSIM, and LPIPS

Each evaluation script has two directory variables near the bottom of the file. Set them to the clean reference directory and the FMA output directory from the run above; use matching filenames in both directories. For example:

```python
# evaluation/PSNR.py
actual_images_folder_absolute_path = r"C:\FMA-data\DEV-224"
attack_sample_folder_absolute_path = r"C:\FMA-output\fma_alexnet_r25_q0.20"

# evaluation/SSIM.py
folder1_path = r"C:\FMA-data\DEV-224"
folder2_path = r"C:\FMA-output\fma_alexnet_r25_q0.20"

# evaluation/LPIPS.py (inside the __main__ block)
folder1_path = r"C:\FMA-data\DEV-224"
folder2_path = r"C:\FMA-output\fma_alexnet_r25_q0.20"
```

Run each metric from the repository root:

```powershell
python evaluation/PSNR.py
python evaluation/SSIM.py
python evaluation/LPIPS.py
```

Each script prints the mean score to the terminal. Higher PSNR and SSIM indicate greater similarity to the clean images; lower LPIPS indicates greater perceptual similarity. The paper uses SSIM window size 3 and LPIPS with the AlexNet feature network (`net="alex"`). The scripts report means, not a combined report file.

## Model and mask configurations

The FMA script runs one model and one `(radius, support fraction)` pair at a time. The paper-selected settings are:

| Model family | Models | Selected `fft_radius` | Selected `high_freq_ratio` |
| --- | --- | ---: | ---: |
| CNN | AlexNet, ResNet-18, DenseNet-121, MobileNetV2 | 25 | 0.20 |
| ViT | ViT-B/16, ViT-B/32 | 25 | 0.55 |

For each run, set `model_current`, import the corresponding torchvision constructor, set `weights_path`, choose the family-specific selected values or a grid pair, and use a unique output directory. The checkpoint filenames and constructors are listed in [MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md).

Selected ResNet-18 CNN run (replace the constructor import and run settings in `FMA.py`):

```python
from torchvision.models import resnet18
model_current = resnet18
weights_path = r"C:\FMA-checkpoints\resnet18-f37072fd.pth"
fft_radius = 25
high_freq_ratio = 0.20
save_path_for_adversarial_samples = r"C:\FMA-output\fma_resnet18_r25_q0.20"
```

Selected ViT-B/16 run (use this configuration instead for a separate run):

```python
from torchvision.models import vit_b_16
model_current = vit_b_16
weights_path = r"C:\FMA-checkpoints\vit_b_16-c867db91.pth"
fft_radius = 25
high_freq_ratio = 0.55
save_path_for_adversarial_samples = r"C:\FMA-output\fma_vit_b16_r25_q0.55"
```

To run a grid point, change `fft_radius` and `high_freq_ratio` to a pair from the family grid and give that run its own output directory. For example:

```python
# CNN grid example: ResNet-18, r=10, q=0.10
fft_radius = 10
high_freq_ratio = 0.10
save_path_for_adversarial_samples = r"C:\FMA-output\grid_resnet18_r10_q0.10"

# ViT grid example: ViT-B/32, r=30, q=0.45
fft_radius = 30
high_freq_ratio = 0.45
save_path_for_adversarial_samples = r"C:\FMA-output\grid_vit_b32_r30_q0.45"
```

The CNN grid uses `r = 5, 10, ..., 40` and `q = 0.05, 0.10, ..., 0.40`; the ViT grid uses `r = 20, 25, ..., 55` and `q = 0.25, 0.30, ..., 0.60`. Each model has 64 grid points. See [EXPERIMENTS.md](docs/EXPERIMENTS.md) for the complete protocol and baseline settings.

## Research materials

Dataset preparation, model checkpoints, and method references are documented in [DATA.md](docs/DATA.md), [MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md), and [REFERENCES.md](docs/REFERENCES.md). The repository does not bundle the DEV images or model checkpoints; obtain them separately as described in those documents. Citation metadata is in [CITATION.cff](CITATION.cff).
