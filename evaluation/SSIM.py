import os

from skimage import io
from skimage.metrics import structural_similarity as ssim


# Compute SSIM with the original window size used in the paper.
def calculate_ssim(img1, img2):
    return ssim(img1, img2, win_size=3)


# Compute SSIM for paired images in two directories.
def calculate_ssim_for_folders(folder1, folder2):
    # This script pairs files in os.listdir order. Verify that paired filenames match.
    file_list1 = os.listdir(folder1)
    file_list2 = os.listdir(folder2)

    # Check that both directories contain the same number of entries.
    if len(file_list1) != len(file_list2):
        raise ValueError("The two directories contain different numbers of entries.")

    ssim_results = []
    total_ssim = 0  # Sum of all computed SSIM values.

    # Iterate over the directory entries in their returned order.
    for file_name1, file_name2 in zip(file_list1, file_list2):
        # Only evaluate pairs with supported image filename extensions.
        if file_name1.endswith(('.png', '.jpg', '.jpeg', '.bmp')) and file_name2.endswith(
                ('.png', '.jpg', '.jpeg', '.bmp')):
            # Build the full file paths for this pair.
            img1_path = os.path.join(folder1, file_name1)
            img2_path = os.path.join(folder2, file_name2)

            # Read the paired images.
            img1 = io.imread(img1_path)
            img2 = io.imread(img2_path)

            # Compute SSIM.
            ssim_value = calculate_ssim(img1, img2)

            # Save the result for this pair.
            ssim_results.append((file_name1, file_name2, ssim_value))
            total_ssim += ssim_value

            # Print the result for the current pair.
            print(f"{file_name1} vs. {file_name2} | SSIM: {ssim_value}")

    # Compute the mean SSIM.
    average_ssim = total_ssim / len(ssim_results) if ssim_results else 0

    # Print the mean SSIM.
    print(f"\nMean SSIM: {average_ssim:.5f}")

    return ssim_results, average_ssim


# Local paths for this run. Replace each placeholder before running.
# PER RUN: Pick the generated directory for the method, model, and FMA parameter group.
# For the recommended FMA group, select radius 25 / ratio 0.20 for a CNN
# or radius 25 / ratio 0.55 for a ViT. Results are printed to the terminal.
folder1_path = r"……"  # Input directory containing the original images.
folder2_path = r"……"  # Input directory containing the generated images for this run.

# Evaluate the selected directories.
ssim_results, average_ssim = calculate_ssim_for_folders(folder1_path, folder2_path)