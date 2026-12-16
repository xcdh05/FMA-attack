import os

from skimage import io
from skimage.metrics import structural_similarity as ssim


# Compute SSIM with this script's configured 3-pixel window.
def calculate_ssim(img1, img2):
    return ssim(img1, img2, win_size=3)


# Compute SSIM for paired images in two directories.
def calculate_ssim_for_folders(folder1, folder2):
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    file_list1 = sorted(f for f in os.listdir(folder1) if f.lower().endswith(valid_exts))
    file_list2 = sorted(f for f in os.listdir(folder2) if f.lower().endswith(valid_exts))

    if file_list1 != file_list2:
        missing = sorted(set(file_list1) - set(file_list2))
        extra = sorted(set(file_list2) - set(file_list1))
        raise ValueError(f"Image filenames differ. Missing outputs: {missing}; extra outputs: {extra}")

    ssim_results = []
    total_ssim = 0  # Sum of all computed SSIM values.

    for file_name in file_list1:
        img1_path = os.path.join(folder1, file_name)
        img2_path = os.path.join(folder2, file_name)

        img1 = io.imread(img1_path)
        img2 = io.imread(img2_path)
        ssim_value = calculate_ssim(img1, img2)

        ssim_results.append((file_name, file_name, ssim_value))
        total_ssim += ssim_value
        print(f"{file_name} | SSIM: {ssim_value}")

    # Compute the mean SSIM.
    average_ssim = total_ssim / len(ssim_results) if ssim_results else 0

    # Print the mean SSIM.
    print(f"\nMean SSIM: {average_ssim:.5f}")

    return ssim_results, average_ssim


# Use the clean DEV references and generated 224 x 224 outputs for this run.
# Local paths for this run. Replace each placeholder before running.
# PER RUN: Pick the generated directory for the method, model, and FMA parameter group.
# For the recommended FMA group, select radius 25 / ratio 0.20 for a CNN
# or radius 25 / ratio 0.55 for a ViT. Results are printed to the terminal.
folder1_path = r"……"  # Input directory containing the original images.
folder2_path = r"……"  # Input directory containing the generated images for this run.

# Evaluate the selected directories.
ssim_results, average_ssim = calculate_ssim_for_folders(folder1_path, folder2_path)
