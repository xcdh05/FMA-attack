# Data preparation

The experiments used the 1,000-image development set (DEV) provided for the NIPS 2017 Adversarial Attacks and Defences Competition. Kurakin et al. (2018), listed in [REFERENCES.md](REFERENCES.md), describe the competition and dataset. The source images were organized as a flat directory of RGB PNG files with numeric filenames and 224 × 224-pixel dimensions.

Example layout:

```text
data/
  originals/
    0001.png
    0002.png
  class_index.json
checkpoints/
  alexnet-owt-7be5be79.pth
outputs/
  fma_alexnet_r25_q0.20/
    0001.png
    0002.png
```

Each run used an image directory, class-index JSON path where required, a checkpoint matching the model constructor, and a separate output directory for its model, method, and parameter configuration.

Image-quality evaluation used the clean DEV images as references and the generated images as outputs. Script settings and run commands are listed in [EXPERIMENTS.md](EXPERIMENTS.md).
