# Experiment guide

Each generation script runs one ImageNet model at a time. The `PER RUN` comments mark settings to review before running. Replace all `……` placeholders with local paths. Use a separate output directory for each run and keep the original input set fixed across comparisons.

## FMA parameter experiments

| Model family | Sweep for `fft_radius` | Sweep for `high_freq_ratio` | Recommended pair (radius, ratio) |
| --- | --- | --- | --- |
| CNN (AlexNet, DenseNet-121, MobileNetV2, ResNet-18) | 5 to 40 in steps of 5 | 0.05 to 0.40 in steps of 0.05 | (25, 0.20) |
| ViT (ViT-B/16, ViT-B/32) | 20 to 55 in steps of 5 | 0.20 to 0.55 in steps of 0.05 | (25, 0.55) |

Run the Cartesian product of the radius and ratio values for 64 combinations per model. In [FMA.py](../attacks/FMA.py), replace the existing radius expression with the chosen radius, set the ratio, and use an output directory named for the model and both parameter values. Keep `iteration_step_size = 0.001` and `max_num_iterative = 200` while changing only the model or mask parameters.

## Untargeted baseline experiments

| Method | Script | Default constructor | Configuration to check |
| --- | --- | --- | --- |
| FGSM | [FGSM.py](../baselines/FGSM.py) | AlexNet | Paths and model constructor in `main()`; 1,000 ImageNet classes |
| FSA | [FSA.py](../baselines/FSA.py) | ViT-B/32 | Model import, `model_current`, paths, and active perturbation bound |
| PGD | [PGD.py](../baselines/PGD.py) | ViT-B/32 | Model import, `model_current`, paths, and active perturbation bound |
| AutoAttack | [AutoAttack.py](../baselines/AutoAttack.py) | ViT-B/32 | Model import, `base_model`, paths, and recorded ensemble settings |
| Sigma-Zero | [sigma_zero.py](../baselines/sigma_zero.py) | AlexNet | Model import, constructor in `main()`, paths, input size, and `k` |

When switching models, use the matching [checkpoint](MODEL_WEIGHTS.md) and a separate output directory. Before reproducing a historical run, verify its perturbation budget, iteration count, and input preprocessing against the run record. The Sigma-Zero script in this repository resizes inputs to 299 × 299. Preserve that size only for runs that used it.

## Evaluate image quality

Set the original and generated directories in the metric script, then run it from the repository root. Use the same method, model, and parameter group when comparing the three metrics.

| Metric | Script | Pairing and output |
| --- | --- | --- |
| PSNR | [PSNR.py](../evaluation/PSNR.py) | Matches same-named PNG files. Use images of the same dimensions. Prints mean and maximum PSNR. |
| SSIM | [SSIM.py](../evaluation/SSIM.py) | Pairs files in the order returned by `os.listdir`. Verify that both directories list matching names in the same order before using the result. Uses `win_size=3`. Prints pair scores and mean SSIM. |
| LPIPS | [LPIPS.py](../evaluation/LPIPS.py) | Sorts filenames independently. Verify identical filename sets. Resizes each original image to the paired output size. Keep `net="alex"` for the paper settings. Prints pair scores and mean LPIPS. |

For the recommended FMA groups, use outputs from radius 25 and ratio 0.20 for CNNs, or radius 25 and ratio 0.55 for ViTs. For a run with resized outputs, prepare a matching reference set at the corresponding size before running PSNR or SSIM.
