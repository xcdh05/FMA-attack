import os
import torch
import lpips
from PIL import Image
from torchvision import transforms


# Select the evaluation device.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Convert RGB images to tensors and normalize them to the [-1, 1] range LPIPS expects.
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


def load_image_tensor(img_path, target_size=None):
    img = Image.open(img_path).convert("RGB")
    if target_size is not None and img.size != target_size:
        img = img.resize(target_size)
    return to_tensor(img).unsqueeze(0).to(device)


# Compute LPIPS for corresponding images in two directories.
def calculate_lpips_for_folders(folder1, folder2, net="alex"):
    # Initialize the LPIPS feature network.
    loss_fn = lpips.LPIPS(net=net).to(device)
    loss_fn.eval()

    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    # Place matching reference and output images in both directories.
    file_list1 = sorted([f for f in os.listdir(folder1) if f.lower().endswith(valid_exts)])
    file_list2 = sorted([f for f in os.listdir(folder2) if f.lower().endswith(valid_exts)])

    if file_list1 != file_list2:
        missing = sorted(set(file_list1) - set(file_list2))
        extra = sorted(set(file_list2) - set(file_list1))
        raise ValueError(f"Image filenames differ. Missing outputs: {missing}; extra outputs: {extra}")

    lpips_results = []
    total_lpips = 0.0

    with torch.no_grad():
        for file_name1, file_name2 in zip(file_list1, file_list2):
            img1_path = os.path.join(folder1, file_name1)
            img2_path = os.path.join(folder2, file_name2)

            # Resize the original image to the corresponding generated image size when needed.
            img2_pil = Image.open(img2_path).convert("RGB")
            img2_tensor = to_tensor(img2_pil).unsqueeze(0).to(device)
            img1_tensor = load_image_tensor(img1_path, target_size=img2_pil.size)

            # Lower LPIPS values indicate greater perceptual similarity.
            lpips_value = loss_fn(img1_tensor, img2_tensor).item()

            lpips_results.append((file_name1, file_name2, lpips_value))
            total_lpips += lpips_value

            print(f"{file_name1} vs. {file_name2} | LPIPS: {lpips_value:.5f}")

    average_lpips = total_lpips / len(lpips_results) if lpips_results else 0.0
    print(f"\nMean LPIPS ({net}): {average_lpips:.5f}")

    return lpips_results, average_lpips


if __name__ == "__main__":
    # Use the clean DEV references and generated outputs for this run.
    # Local paths for this run. Replace each placeholder before running.
    # PER RUN: Pick the generated directory for the method, model, and FMA parameter group.
    # For the recommended FMA group, select radius 25 / ratio 0.20 for a CNN
    # or radius 25 / ratio 0.55 for a ViT. Results are printed to the terminal.
    folder1_path = r"……"  # Input directory containing the original images.
    folder2_path = r"……"  # Input directory containing the generated images for this run.

    # Keep net="alex" for the paper. This selects the LPIPS feature network.
    lpips_results, average_lpips = calculate_lpips_for_folders(folder1_path, folder2_path, net="alex")
