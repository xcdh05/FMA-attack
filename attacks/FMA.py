import os
import json
import time
import math
from collections import OrderedDict

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import alexnet

# Use the complete 1,000-image NIPS 2017 DEV set. The evaluated models have 1,000 ImageNet classes.
# CNN grid: radius 5 to 40 frequency bins; support fraction q 0.05 to 0.40.
# ViT grid: radius 20 to 55 frequency bins; support fraction q 0.25 to 0.60.
# Selected paper settings (radius, q): CNN (25, 0.20), ViT (25, 0.55).
# Each grid has 64 combinations per model. Run one model and one combination at a time.

# ======================== Experiment configuration ========================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Preprocess the original images.
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Preprocess images for iterative evaluation. The inputs are already 224 x 224.
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Keep the step size and iteration count below when changing only the model or mask settings.
iteration_step_size = 0.001
max_num_iterative = 200

# PER RUN: Set radius r in frequency bins and support fraction q for the selected model family.
fft_radius = 20  # Current working value; use 25 for either selected paper configuration.
high_freq_ratio = 0.2  # Support fraction q, applied separately to each RGB channel.

# PER RUN (model changes): Update this constructor, its torchvision import, and weights_path together.
# The default constructor uses the AlexNet ImageNet checkpoint listed in docs/MODEL_WEIGHTS.md.
model_current = alexnet

# Local paths for this run. Replace each placeholder before running.
# Use a separate output directory for each model and mask parameter combination.
# Example folder name: alexnet fft_radius=25 high_freq_ratio=0.20
folder_path = r"……"  # Input directory containing the original experiment images.
save_path_for_adversarial_samples = r"……"  # Output directory for generated images. Change it for each run.
weights_path = r"……"  # Checkpoint file for the selected model. Change it when switching models.
json_absolute_path = r"……"  # Class-index JSON file mapping class IDs to labels.

# ======================== Base attack class (from attack.py). ========================
def wrapper_method(func):
    def wrapper_func(self, *args, **kwargs):
        result = func(self, *args, **kwargs)
        for atk in self.__dict__.get("_attacks").values():
            eval("atk." + func.__name__ + "(*args, **kwargs)")
        return result

    return wrapper_func


class Attack(object):
    def __init__(self, name, model):
        self.attack = name
        self._attacks = OrderedDict()

        self.set_model(model)
        try:
            self.device = next(model.parameters()).device
        except Exception:
            self.device = None
            print("Failed to set device automatically, please try set_device() manual.")

        self.attack_mode = "default"
        self.supported_mode = ["default"]
        self.targeted = False
        self._target_map_function = None

        self.normalization_used = None
        self._normalization_applied = None
        if self.model.__class__.__name__ == "RobModel":
            self._set_rmodel_normalization_used(model)

        self._model_training = False
        self._batchnorm_training = False
        self._dropout_training = False

    def forward(self, inputs, labels=None, *args, **kwargs):
        raise NotImplementedError

    @wrapper_method
    def set_model(self, model):
        self.model = model
        self.model_name = model.__class__.__name__

    def get_logits(self, inputs, labels=None, *args, **kwargs):
        if self._normalization_applied is False:
            inputs = self.normalize(inputs)
        return self.model(inputs)

    @wrapper_method
    def _set_normalization_applied(self, flag):
        self._normalization_applied = flag

    @wrapper_method
    def set_device(self, device):
        self.device = device

    @wrapper_method
    def _set_rmodel_normalization_used(self, model):
        mean = getattr(model, "mean", None)
        std = getattr(model, "std", None)
        if (mean is not None) and (std is not None):
            if isinstance(mean, torch.Tensor):
                mean = mean.cpu().numpy()
            if isinstance(std, torch.Tensor):
                std = std.cpu().numpy()
            if (mean != 0).all() or (std != 1).all():
                self.set_normalization_used(mean, std)

    @wrapper_method
    def set_normalization_used(self, mean, std):
        self.normalization_used = {}
        n_channels = len(mean)
        mean = torch.tensor(mean).reshape(1, n_channels, 1, 1)
        std = torch.tensor(std).reshape(1, n_channels, 1, 1)
        self.normalization_used["mean"] = mean
        self.normalization_used["std"] = std
        self._set_normalization_applied(True)

    def normalize(self, inputs):
        mean = self.normalization_used["mean"].to(inputs.device)
        std = self.normalization_used["std"].to(inputs.device)
        return (inputs - mean) / std

    def inverse_normalize(self, inputs):
        mean = self.normalization_used["mean"].to(inputs.device)
        std = self.normalization_used["std"].to(inputs.device)
        return inputs * std + mean

    def get_mode(self):
        return self.attack_mode

    @wrapper_method
    def set_mode_default(self):
        self.attack_mode = "default"
        self.targeted = False
        print("Attack mode is changed to 'default.'")

    @wrapper_method
    def _set_mode_targeted(self, mode, quiet):
        if "targeted" not in self.supported_mode:
            raise ValueError("Targeted mode is not supported.")
        self.targeted = True
        self.attack_mode = mode
        if not quiet:
            print("Attack mode is changed to '%s'." % mode)

    @wrapper_method
    def set_mode_targeted_by_function(self, target_map_function, quiet=False):
        self._set_mode_targeted("targeted(custom)", quiet)
        self._target_map_function = target_map_function

    @wrapper_method
    def set_mode_targeted_random(self, quiet=False):
        self._set_mode_targeted("targeted(random)", quiet)
        self._target_map_function = self.get_random_target_label

    @wrapper_method
    def set_mode_targeted_least_likely(self, kth_min=1, quiet=False):
        self._set_mode_targeted("targeted(least-likely)", quiet)
        assert kth_min > 0
        self._kth_min = kth_min
        self._target_map_function = self.get_least_likely_label

    @wrapper_method
    def set_mode_targeted_by_label(self, quiet=False):
        self._set_mode_targeted("targeted(label)", quiet)
        self._target_map_function = "function is a string"

    @wrapper_method
    def set_model_training_mode(
            self, model_training=False, batchnorm_training=False, dropout_training=False
    ):
        self._model_training = model_training
        self._batchnorm_training = batchnorm_training
        self._dropout_training = dropout_training

    @wrapper_method
    def _change_model_mode(self, given_training):
        if self._model_training:
            self.model.train()
            for _, m in self.model.named_modules():
                if not self._batchnorm_training and "BatchNorm" in m.__class__.__name__:
                    m.eval()
                if not self._dropout_training and "Dropout" in m.__class__.__name__:
                    m.eval()
        else:
            self.model.eval()

    @wrapper_method
    def _recover_model_mode(self, given_training):
        if given_training:
            self.model.train()

    @torch.no_grad()
    def get_output_with_eval_nograd(self, inputs):
        given_training = self.model.training
        if given_training:
            self.model.eval()
        outputs = self.get_logits(inputs)
        if given_training:
            self.model.train()
        return outputs

    def get_target_label(self, inputs, labels=None):
        if self._target_map_function is None:
            raise ValueError("target_map_function is not initialized by set_mode_targeted.")
        if self._attack_mode == "targeted(label)":
            return labels
        return self._target_map_function(inputs, labels)

    @torch.no_grad()
    def get_least_likely_label(self, inputs, labels=None):
        outputs = self.get_output_with_eval_nograd(inputs)
        if labels is None:
            _, labels = torch.max(outputs, dim=1)
        n_classes = outputs.shape[-1]

        target_labels = torch.zeros_like(labels)
        for counter in range(labels.shape[0]):
            l = list(range(n_classes))
            l.remove(labels[counter])
            _, t = torch.kthvalue(outputs[counter][l], self._kth_min)
            target_labels[counter] = l[t]

        return target_labels.long().to(self.device)

    @torch.no_grad()
    def get_random_target_label(self, inputs, labels=None):
        outputs = self.get_output_with_eval_nograd(inputs)
        if labels is None:
            _, labels = torch.max(outputs, dim=1)
        n_classes = outputs.shape[-1]

        target_labels = torch.zeros_like(labels)
        for counter in range(labels.shape[0]):
            l = list(range(n_classes))
            l.remove(labels[counter])
            t = (len(l) * torch.rand([1])).long().to(self.device)
            target_labels[counter] = l[t]

        return target_labels.long().to(self.device)

    def __call__(self, inputs, labels=None, *args, **kwargs):
        given_training = self.model.training
        self._change_model_mode(given_training)

        if self._normalization_applied is True:
            inputs = self.inverse_normalize(inputs)
            self._set_normalization_applied(False)

            adv_inputs = self.forward(inputs, labels, *args, **kwargs)

            adv_inputs = self.normalize(adv_inputs)
            self._set_normalization_applied(True)
        else:
            adv_inputs = self.forward(inputs, labels, *args, **kwargs)

        self._recover_model_mode(given_training)
        return adv_inputs

    def __repr__(self):
        info = self.__dict__.copy()
        del_keys = ["model", "attack", "supported_mode"]
        for key in info.keys():
            if key[0] == "_":
                del_keys.append(key)
        for key in del_keys:
            del info[key]
        info["attack_mode"] = self.attack_mode
        info["normalization_used"] = self.normalization_used is not None
        return self.attack + "(" + ", ".join(f"{k}={v}" for k, v in info.items()) + ")"

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        attacks = self.__dict__.get("_attacks")

        def get_all_values(items, stack=[]):
            if items not in stack:
                stack.append(items)
                if isinstance(items, (list, dict)):
                    if isinstance(items, dict):
                        items = list(items.keys()) + list(items.values())
                    for item in items:
                        yield from get_all_values(item, stack)
                elif isinstance(items, Attack):
                    yield items
            elif isinstance(items, Attack):
                yield items

        for num, value in enumerate(get_all_values(value)):
            attacks[name + "." + str(num)] = value
            for subname, subvalue in value.__dict__.get("_attacks").items():
                attacks[name + "." + subname] = subvalue


# ======================== High-frequency mask extraction ========================
def get_high_freq_mask_single_channel(single_channel_matrix, radius, ratio):
    """Return an (H, W) binary mask for the strongest fraction of high-pass responses."""
    rows, cols = single_channel_matrix.shape
    crow, ccol = rows // 2, cols // 2

    f_transform = np.fft.fft2(single_channel_matrix)
    f_shift = np.fft.fftshift(f_transform)

    # Zero frequencies within the central radius of the high-pass mask.
    freq_mask = np.ones((rows, cols), dtype=np.uint8)
    y, x = np.ogrid[:rows, :cols]
    center_mask = (x - ccol) ** 2 + (y - crow) ** 2 <= radius ** 2
    freq_mask[center_mask] = 0

    filtered_f_shift = f_shift * freq_mask
    filtered_f = np.fft.ifftshift(filtered_f_shift)
    filtered_image = np.abs(np.fft.ifft2(filtered_f))

    # Select the top-k pixels by high-frequency response.
    spatial_mask = np.zeros((rows, cols), dtype=np.float32)
    k = int(rows * cols * ratio)
    if k >= rows * cols:
        spatial_mask.fill(1.0)
    elif k > 0:
        indices = np.unravel_index(np.argsort(filtered_image.ravel())[-k:], filtered_image.shape)
        spatial_mask[indices] = 1.0

    return spatial_mask


def get_high_freq_mask(actual_image_matrix, radius, ratio, target_device):
    """Build one mask per channel from a (3, H, W) image and return a (1, 3, H, W) tensor."""
    masks = [
        get_high_freq_mask_single_channel(actual_image_matrix[c], radius, ratio)
        for c in range(3)
    ]
    mask_np = np.stack(masks, axis=0)  # (3, H, W)
    return torch.from_numpy(mask_np).unsqueeze(0).to(target_device)  # (1, 3, H, W)


# ======================== Optimized helpers and PGD ========================
# Use float64 constants to match the original con_transform.
_FACTORS = np.array([[0.229, 0.485], [0.224, 0.456], [0.225, 0.406]], dtype=np.float64)


def predict_image_from_rgb_matrices(adv_image, model, target_device):
    """Reuse the loaded model for inference without reloading the checkpoint."""
    img_array = np.transpose(adv_image, (1, 2, 0)).astype(np.uint8)
    img = Image.fromarray(img_array)
    img_tensor = eval_transform(img).unsqueeze(0).to(target_device)
    with torch.no_grad():
        output = model(img_tensor).squeeze(0)
        predicted_class_index = torch.argmax(output).item()
    return predicted_class_index


def con_transform(actual_image_transform_matrix, adversarial_sample_transform_matrix, actual_image_matrix):
    adv_image = actual_image_matrix.copy()
    adversarial_sample_transform_matrix = adversarial_sample_transform_matrix.cpu().numpy()

    for c in range(3):
        actual_transform = actual_image_transform_matrix[c]
        adversarial_transform = adversarial_sample_transform_matrix[c]
        actual_image = actual_image_matrix[c]

        restored = (adversarial_transform * _FACTORS[c, 0] + _FACTORS[c, 1]) * 255.0
        adv_image[c] = np.where(
            adversarial_transform > actual_transform,
            np.ceil(restored),
            np.where(
                adversarial_transform < actual_transform,
                np.floor(restored),
                actual_image,
            ),
        )

    np.clip(adv_image, 0, 255, out=adv_image)
    return adv_image


class PGD(Attack):
    def __init__(self, model, eps=32 / 255 * (2.4285 + 2.0357), alpha=1 / 255, steps=10, random_start=True):
        super().__init__("PGD", model)
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start
        self.supported_mode = ["default", "targeted"]

        # Preallocate the channel bounds to avoid repeated slicing and copying.
        self._img_min = torch.tensor([-2.1179, -2.0357, -1.8044], device=self.device).view(1, 3, 1, 1)
        self._img_max = torch.tensor([2.2489, 2.4285, 2.64], device=self.device).view(1, 3, 1, 1)
        # PER RUN (budget changes): Active per-channel perturbation bound, in 8-bit pixel levels.
        # Current bound: 32 pixel levels per channel.
        # Per-channel perturbation bound: 32 pixel levels.
        self._delta_bound = torch.tensor([0.54784, 0.56000, 0.55744], device=self.device).view(1, 3, 1, 1)

        # # Per-channel perturbation bound: 8 pixel levels.
        # self._delta_bound = torch.tensor([0.13699, 0.14005, 0.13943], device=self.device).view(1, 3, 1, 1)
        # # Per-channel perturbation bound: 6 pixel levels.
        # self._delta_bound = torch.tensor([0.10274, 0.10504, 0.10456], device=self.device).view(1, 3, 1, 1)
        # # Per-channel perturbation bound: 4 pixel levels.
        # self._delta_bound = torch.tensor([0.06849, 0.07002, 0.06970], device=self.device).view(1, 3, 1, 1)
        # # Per-channel perturbation bound: 3 pixel levels.
        # self._delta_bound = torch.tensor([0.05137, 0.05252, 0.05228], device=self.device).view(1, 3, 1, 1)
        # # Per-channel perturbation bound: 2 pixel levels.
        # self._delta_bound = torch.tensor([0.03424, 0.03501, 0.03485], device=self.device).view(1, 3, 1, 1)
        # # Per-channel perturbation bound: 1 pixel level.
        # self._delta_bound = torch.tensor([0.01712, 0.01750, 0.01742], device=self.device).view(1, 3, 1, 1)

        self._loss = nn.CrossEntropyLoss()

    def forward(self, images, labels, actual_image_transform_matrix, actual_image_matrix, hf_mask=None):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        true_label = labels.item()

        low_freq_mask_np = None
        if hf_mask is not None:
            hf_mask = hf_mask.to(device=self.device, dtype=images.dtype)
            # Precompute the (3, H, W) low-frequency mask to avoid repeated CPU copies.
            low_freq_mask_np = (hf_mask.squeeze(0).detach().cpu().numpy() == 0.0)

        if self.targeted:
            target_labels = self.get_target_label(images, labels)

        adv_images = images.clone().detach()

        if self.random_start:
            adv_images = adv_images + torch.empty_like(adv_images).uniform_(-self.eps, self.eps)
            # Preserve the original clipping behavior.
            adv_images = torch.clamp(images, min=self._img_min, max=self._img_max).detach()

        for step in range(self.steps):
            print("Iteration: ", step + 1)
            adv_images.requires_grad = True
            outputs = self.get_logits(adv_images)

            if self.targeted:
                cost = -self._loss(outputs, target_labels)
            else:
                cost = self._loss(outputs, labels)

            grad = torch.autograd.grad(
                cost, adv_images, retain_graph=False, create_graph=False
            )[0]

            step_perturbation = self.alpha * grad.sign()
            if hf_mask is not None:
                # Apply the perturbation only inside the high-frequency mask.
                adv_images = adv_images.detach() + step_perturbation * hf_mask
                delta = torch.clamp(adv_images - images, min=-self._delta_bound, max=self._delta_bound) * hf_mask
                clamped = torch.clamp(images + delta, min=self._img_min, max=self._img_max)
                adv_images = torch.where(hf_mask > 0, clamped, images).detach()
            else:
                adv_images = adv_images.detach() + step_perturbation
                delta = torch.clamp(adv_images - images, min=-self._delta_bound, max=self._delta_bound)
                adv_images = torch.clamp(images + delta, min=self._img_min, max=self._img_max).detach()

            adv_image = con_transform(
                actual_image_transform_matrix,
                adv_images.squeeze(0),
                actual_image_matrix,
            )

            # Restore the original pixel values outside the mask after conversion.
            if low_freq_mask_np is not None:
                adv_image[low_freq_mask_np] = actual_image_matrix[low_freq_mask_np]

            iterative_image_top1_label = predict_image_from_rgb_matrices(
                adv_image, self.model, self.device
            )
            if iterative_image_top1_label != true_label:
                return adv_image
        return adv_image


# ======================== Main entry point ========================
def sort_func(file_name):
    return int("".join(filter(str.isdigit, file_name)))


if __name__ == "__main__":
    assert os.path.exists(json_absolute_path), f"file: '{json_absolute_path}' dose not exist."
    assert os.path.exists(weights_path), f"file: '{weights_path}' dose not exist."
    os.makedirs(save_path_for_adversarial_samples, exist_ok=True)

    with open(json_absolute_path, "r") as f:
        class_indict = json.load(f)

    # Load the model and initialize the attack once per run.
    model = model_current(num_classes=1000).to(device)  # ImageNet class count.
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    atk = PGD(model, alpha=iteration_step_size, steps=max_num_iterative)

    file_list = sorted(os.listdir(folder_path), key=sort_func)
    total = 0
    success = 0

    attack_start_time = time.time()
    for file_name in file_list:
        print("\n===== Processing image:", file_name, "=====")
        image_path = os.path.join(folder_path, file_name)
        assert os.path.exists(image_path), f"file: '{image_path}' dose not exist."

        raw_img = Image.open(image_path)

        # Resize the original image and extract three RGB channels as in the original implementation.
        image_rgb_pil = raw_img.convert("RGB").resize((224, 224))
        actual_image = np.array(image_rgb_pil)
        actual_image_matrix = np.transpose(actual_image, (2, 0, 1)).astype(np.float64)

        # Build one fixed spatial support mask per RGB channel (1, 3, 224, 224).
        hf_mask = get_high_freq_mask(actual_image_matrix, fft_radius, high_freq_ratio, device)

        actual_image_transform_matrix = np.empty((3, 224, 224), dtype=np.float64)
        actual_image_transform_matrix[0] = ((actual_image_matrix[0] / 255.0) - 0.485) / 0.229
        actual_image_transform_matrix[1] = ((actual_image_matrix[1] / 255.0) - 0.456) / 0.224
        actual_image_transform_matrix[2] = ((actual_image_matrix[2] / 255.0) - 0.406) / 0.225

        image_tensor = data_transform(image_rgb_pil).unsqueeze(0).to(device)

        # Use the clean-image top-1 prediction as the untargeted reference label.
        img_for_pred = data_transform(raw_img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(img_for_pred).squeeze(0)
            top_index = torch.argmax(output).item()
        label = torch.tensor([top_index], device=device)

        adv_image = atk(image_tensor, label, actual_image_transform_matrix, actual_image_matrix, hf_mask=hf_mask)

        # Check whether the adversarial image changes the prediction.
        pred_adv = predict_image_from_rgb_matrices(adv_image, model, device)
        total += 1
        if pred_adv != top_index:
            success += 1
            print(f"Attack succeeded | Original prediction: {top_index}, adversarial prediction: {pred_adv}")
        else:
            print(f"Attack failed | Original prediction: {top_index}, adversarial prediction: {pred_adv}")

        image_rgb = np.transpose(adv_image, (1, 2, 0)).astype(np.uint8)
        image_pil = Image.fromarray(image_rgb)
        new_image_path = os.path.join(save_path_for_adversarial_samples, str(file_name))
        image_pil.save(new_image_path)

    attack_time = time.time() - attack_start_time
    print("\n==================== Summary ====================")
    print(f"Total samples: {total}")
    print(f"Successful attacks: {success}")
    print(f"Attack success rate: {success / total * 100:.2f} %")
    print("Mean attack time per image:", attack_time / total, "s")
