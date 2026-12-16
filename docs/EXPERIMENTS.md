# Experiment guide

## Evaluation Protocol

The evaluation used the 1,000 NIPS 2017 competition DEV images described in [DATA.md](DATA.md) and the corresponding checkpoints listed in [MODEL_WEIGHTS.md](MODEL_WEIGHTS.md). The same image set was used for every model and method, with a separate output directory for each run. Dataset and method citations are listed in [REFERENCES.md](REFERENCES.md).

Each generation run processed one model. Its input directory, output directory, checkpoint, and required class-index path were configured in the corresponding script. Commands were run from the repository root.

## FMA

The radius `r` is measured in frequency bins. The support fraction `q` is applied separately to each RGB channel.

| Model family | Radius `r` grid | Support fraction `q` grid | Paper-selected `(r, q)` |
| --- | --- | --- | --- |
| CNN: AlexNet, ResNet-18, DenseNet-121, MobileNetV2 | 5, 10, ..., 40 | 0.05, 0.10, ..., 0.40 | (25, 0.20) |
| ViT: ViT-B/16, ViT-B/32 | 20, 25, ..., 55 | 0.25, 0.30, ..., 0.60 | (25, 0.55) |

Each model was evaluated with 64 `(r, q)` combinations. The selected settings above are the paper's family-level configurations; use them when reproducing the main comparison. The default values in [FMA.py](../attacks/FMA.py) are the selected AlexNet/CNN values (`r=25`, `q=0.20`). For ViTs, set `high_freq_ratio = 0.55`.

### Configure a model run

`attacks/FMA.py` processes one model and one `(r, q)` pair per run. For each model, update the torchvision constructor import, `model_current`, `weights_path`, and output directory together. Keep the image directory and class-index JSON fixed across runs. Checkpoint filenames are listed in [MODEL_WEIGHTS.md](MODEL_WEIGHTS.md).

| Example run | Constructor (`model_current`) | Checkpoint filename | `fft_radius` | `high_freq_ratio` | Example output directory |
| --- | --- | --- | ---: | ---: | --- |
| Selected AlexNet | `alexnet` | `alexnet-owt-7be5be79.pth` | 25 | 0.20 | `fma_alexnet_r25_q0.20` |
| Selected ResNet-18 | `resnet18` | `resnet18-f37072fd.pth` | 25 | 0.20 | `fma_resnet18_r25_q0.20` |
| Selected DenseNet-121 | `densenet121` | `densenet121-a639ec97.pth` | 25 | 0.20 | `fma_densenet121_r25_q0.20` |
| Selected MobileNetV2 | `mobilenet_v2` | `mobilenet_v2-b0353104.pth` | 25 | 0.20 | `fma_mobilenet_v2_r25_q0.20` |
| Selected ViT-B/16 | `vit_b_16` | `vit_b_16-c867db91.pth` | 25 | 0.55 | `fma_vit_b16_r25_q0.55` |
| Selected ViT-B/32 | `vit_b_32` | `vit_b_32-d86f8d99.pth` | 25 | 0.55 | `fma_vit_b32_r25_q0.55` |

For example, to switch from the default AlexNet to ResNet-18, change the import at the top of `FMA.py` and the model/path settings together:

```python
from torchvision.models import resnet18  # import the selected constructor

model_current = resnet18
weights_path = r"C:\FMA-checkpoints\resnet18-f37072fd.pth"
fft_radius = 25
high_freq_ratio = 0.20
save_path_for_adversarial_samples = r"C:\FMA-output\fma_resnet18_r25_q0.20"
```

For ViT-B/32, use `from torchvision.models import vit_b_32`, set `model_current = vit_b_32`, select `vit_b_32-d86f8d99.pth`, and use `fft_radius = 25`, `high_freq_ratio = 0.55`. Change the import, constructor, checkpoint, and output path as a unit to avoid evaluating a model with a mismatched checkpoint.

### Run a grid point

To reproduce a non-selected grid cell, use the same model/checkpoint settings and change only `fft_radius`, `high_freq_ratio`, and the output directory. Example CNN grid point (ResNet-18, `r=10`, `q=0.10`):

```python
fft_radius = 10
high_freq_ratio = 0.10
save_path_for_adversarial_samples = r"C:\FMA-output\grid_resnet18_r10_q0.10"
```

Example ViT grid point (ViT-B/32, `r=30`, `q=0.45`):

```python
fft_radius = 30
high_freq_ratio = 0.45
save_path_for_adversarial_samples = r"C:\FMA-output\grid_vit_b32_r30_q0.45"
```

Run each configured experiment from the repository root:

```powershell
python attacks/FMA.py
```

Use a separate output directory for every model and grid point so files from one run cannot be mixed with another. The script prints the number of successful prediction changes and the ASR for that run.

## Baselines

| Method | Script | Model and main settings used |
| --- | --- | --- |
| FGSM | [FGSM.py](../baselines/FGSM.py) | AlexNet; candidate step increment `0.001`; budget parameter `degree = 32`. |
| FSA | [FSA.py](../baselines/FSA.py) | ViT-B/32; step size `0.001`; momentum decay `1`; 100 iterations; per-channel bound about 32 pixel levels. |
| PGD | [PGD.py](../baselines/PGD.py) | ViT-B/32; step size `0.001`; 100 iterations; per-channel bound about 32 pixel levels. |
| AutoAttack | [AutoAttack.py](../baselines/AutoAttack.py) | ViT-B/32; Linf budget `32/255`; step size `1/255`; 100 APGD/APGDT/FAB steps; 5,000 Square queries. |
| SigmaZero | [sigma_zero.py](../baselines/sigma_zero.py) | AlexNet; 224 × 224 inputs; `k = 100`. |

Each baseline used its listed model and settings, with a matching checkpoint and separate output directory for each method and model.

```powershell
python baselines/FGSM.py
python baselines/FSA.py
python baselines/PGD.py
python baselines/AutoAttack.py
python baselines/sigma_zero.py
```

## Image-quality metrics

Each metric run used the clean DEV reference directory and the generated-output directory for the selected method and model. Both paths were configured in the metric script, which was run from the repository root.

| Metric | Script | Inputs and setting |
| --- | --- | --- |
| PSNR | [PSNR.py](../evaluation/PSNR.py) | Same-named PNG pairs with matching dimensions. |
| SSIM | [SSIM.py](../evaluation/SSIM.py) | Clean reference and generated-output directories; window size 3. |
| LPIPS | [LPIPS.py](../evaluation/LPIPS.py) | Matching image filenames; AlexNet feature network; RGB tensors scaled to [-1, 1]. |

```powershell
python evaluation/PSNR.py
python evaluation/SSIM.py
python evaluation/LPIPS.py
```
