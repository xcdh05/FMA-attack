import os

import numpy as np
import torch
from skimage.io import imread
from skimage.metrics import peak_signal_noise_ratio as psnr


def read_matrix(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
        matrix = [list(map(float, line.split())) for line in lines]
    return np.array(matrix)


def sort_func(file_name):
    return int(''.join(filter(str.isdigit, file_name)))


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Local paths for this run. Replace each placeholder before running.
actual_images_folder_absolute_path = r"……"  # Input directory containing the 224 x 224 clean DEV reference PNGs.
# PER RUN: Pick the generated directory for the method, model, and FMA parameter group.
# For the recommended FMA group, select radius 25 / ratio 0.20 for a CNN
# or radius 25 / ratio 0.55 for a ViT. Results are printed to the terminal.
attack_sample_folder_absolute_path = r"……"  # Input directory containing the generated PNG images for this run.
# The paper pairs by filename and uses same-sized image arrays for PSNR.
image_files = sorted([f for f in os.listdir(actual_images_folder_absolute_path) if f.lower().endswith('.png')], key=sort_func)
output_files = sorted([f for f in os.listdir(attack_sample_folder_absolute_path) if f.lower().endswith('.png')], key=sort_func)
if image_files != output_files:
    missing = sorted(set(image_files) - set(output_files))
    extra = sorted(set(output_files) - set(image_files))
    raise ValueError(f"Image filenames differ. Missing outputs: {missing}; extra outputs: {extra}")

# Record the total number of original images
image_num = 0

psnr_current = 0

psnr_total = 0

psnr_max = 0

for image_file in image_files:
    print(f"The image number currently being processed is: {image_file}")
    image_num = image_num + 1

    actual_image_absolute_path = os.path.join(actual_images_folder_absolute_path, image_file)

    attack_sample_absolute_path = os.path.join(attack_sample_folder_absolute_path, image_file)

    image1 = imread(actual_image_absolute_path)
    image2 = imread(attack_sample_absolute_path)

    # Compute the PSNR of this image pair.
    psnr_current = psnr(image1, image2)
    psnr_total = psnr_total + psnr_current

    if psnr_current > psnr_max:
        psnr_max = psnr_current

    av = psnr_total / image_num
# Print the mean and maximum PSNR.
print(f"{av:.5f}")
print(psnr_max)
