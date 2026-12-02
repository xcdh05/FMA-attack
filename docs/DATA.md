# Data preparation

The scripts expect a directory of original RGB images and a separate directory for each run's generated images. Obtain the input images under the [ImageNet access terms](https://www.image-net.org/download.php). The experiment protocol specifies a fixed set of 1,000 ImageNet images. Use the same set across all comparisons. The repository does not provide the list of image identifiers.

Example layout for local inputs and outputs:

```text
data/
  originals/
    0001.png
    0002.png
  class_index.json
checkpoints/
  alexnet-owt-7be5be79.pth
outputs/
  fma_alexnet_r25_ratio0.20/
    0001.png
    0002.png
```

Keep the original input folder flat. Use PNG files with numeric identifiers in their names because several scripts sort filenames by their digits. When a script has a `json_absolute_path` setting, point it to the class-index JSON used with the selected checkpoint. It maps model class indices to labels and is separate from image-level ground truth.

Before running a metric, compare the original and generated filename sets. For SSIM also verify listing order as described in the [experiment guide](EXPERIMENTS.md). Keep datasets, checkpoints, and raw outputs outside the files committed to Git.
