# Experiment guide

## Evaluation Protocol

The evaluation used the 1,000 NIPS 2017 competition DEV images described in [DATA.md](DATA.md) and the corresponding checkpoints listed in [MODEL_WEIGHTS.md](MODEL_WEIGHTS.md). The same image set was used for every model and method, with a separate output directory for each run. Dataset and method citations are listed in [REFERENCES.md](REFERENCES.md).

Each generation run processed one model. Its input directory, output directory, checkpoint, and required class-index path were configured in the corresponding script. Commands were run from the repository root.

## FMA

The radius `r` is measured in frequency bins. The support fraction `q` is applied separately to each RGB channel.

| Model family | Radius `r` values | Support fraction `q` values | Selected configuration `(r, q)` |
| --- | --- | --- | --- |
| CNN: AlexNet, ResNet-18, DenseNet-121, MobileNetV2 | 5, 10, ..., 40 | 0.05, 0.10, ..., 0.40 | (25, 0.20) |
| ViT: ViT-B/16, ViT-B/32 | 20, 25, ..., 55 | 0.25, 0.30, ..., 0.60 | (25, 0.55) |

Each model was evaluated with 64 radius and support-fraction combinations. The selected configuration used the listed radius and support fraction for its model family.

In [FMA.py](../attacks/FMA.py), the run parameters were `fft_radius`, `high_freq_ratio`, `iteration_step_size`, and `max_num_iterative`. The selected CNN values were `25` and `0.20`; the selected ViT values were `25` and `0.55`. AlexNet used the script's default constructor. Other evaluated models were selected through the torchvision import, `model_current`, and matching checkpoint.

```powershell
python attacks/FMA.py
```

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
