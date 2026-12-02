"""
Merged & Accelerated FGSM White-Box Attack Script
Merged from attack.py, FGSM.py, and fgsm attack.py to speed up execution while preserving the original output.

Performance changes:
1. Load the model and its checkpoint once per run.
2. Compute the original image gradient once per image because each candidate starts from that image.
3. Evaluate candidates in order in GPU batches to retain the first successful iteration.
4. Match the original NumPy float64 comparisons and float32 inverse normalization.
5. Remove plot rendering and repeated image and JSON reads from the loop.
"""

import json
import os
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.models import alexnet


# ==============================================================================
# 1. Base Attack Class (from attack.py)
# ==============================================================================
def wrapper_method(func):
    def wrapper_func(self, *args, **kwargs):
        result = func(self, *args, **kwargs)
        for atk in self.__dict__.get("_attacks").values():
            getattr(atk, func.__name__)(*args, **kwargs)
        return result

    return wrapper_func


class Attack(object):
    r"""
    Base class for all attacks.
    """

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
        logits = self.model(inputs)
        return logits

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
                if not self._batchnorm_training:
                    if "BatchNorm" in m.__class__.__name__:
                        m.eval()
                if not self._dropout_training:
                    if "Dropout" in m.__class__.__name__:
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
            raise ValueError(
                "target_map_function is not initialized by set_mode_targeted."
            )
        if self.attack_mode == "targeted(label)":
            target_labels = labels
        else:
            target_labels = self._target_map_function(inputs, labels)
        return target_labels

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
        for key in list(info.keys()):
            if key[0] == "_":
                del_keys.append(key)
        for key in del_keys:
            info.pop(key, None)
        info["attack_mode"] = self.attack_mode
        info["normalization_used"] = self.normalization_used is not None
        return (
            self.attack
            + "("
            + ", ".join("{}={}".format(key, val) for key, val in info.items())
            + ")"
        )

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        attacks = self.__dict__.get("_attacks")

        def get_all_values(items, stack=None):
            if stack is None:
                stack = []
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

        if attacks is not None:
            for num, val in enumerate(get_all_values(value)):
                attacks[name + "." + str(num)] = val
                for subname, subvalue in val.__dict__.get("_attacks").items():
                    attacks[name + "." + subname] = subvalue


# ==============================================================================
# 2. Accelerated FGSM Class (from FGSM.py)
# ==============================================================================
class FGSM(Attack):
    """
    Accelerated implementation designed to match the original FGSM.py output.
    - Compute the gradient direction once on the original image.
    - Evaluate candidate step sizes alpha * iteration in order.
    - Batch channel clipping, quantization, normalization, and inference on the GPU.
    - Return the first uint8 candidate that changes the model prediction.
    """

    def __init__(
        self,
        model,
        eps=8 / 255,
        alpha=0.001,
        max_iter=560,
        eval_batch_size=64,
        verbose=False,
    ):
        super().__init__("FGSM", model)
        self.eps = eps
        self.alpha = alpha
        self.max_iter = max_iter
        self.eval_batch_size = eval_batch_size
        self.verbose = verbose
        self.supported_mode = ["default", "targeted"]

        # Preallocate constant tensors to avoid creating or copying them inside the loop.
        self._min_vals = torch.tensor([-2.1179, -2.0357, -1.8044], device=self.device).view(1, 3, 1, 1)
        self._max_vals = torch.tensor([2.2489, 2.4285, 2.64], device=self.device).view(1, 3, 1, 1)

        self._std_f32 = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._mean_f32 = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        # Precompute the candidate step sizes using Python's float64 multiplication.
        self._all_alphas = torch.tensor(
            [self.alpha * i for i in range(1, self.max_iter + 1)],
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 1, 1, 1)

        self._loss_fn = nn.CrossEntropyLoss()

    def forward(self, images, labels, actual_image_transform_matrix, actual_image_matrix):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        orig_label = labels.item()

        if self.targeted:
            target_labels = self.get_target_label(images, labels)

        # All candidates start from the original image, so compute its gradient once.
        adv_init = images.clone().detach().requires_grad_(True)
        outputs = self.get_logits(adv_init)
        cost = -self._loss_fn(outputs, target_labels) if self.targeted else self._loss_fn(outputs, labels)
        grad = torch.autograd.grad(cost, adv_init, retain_graph=False, create_graph=False)[0]
        grad_sign = grad.sign().detach()

        actual_transform_t = torch.as_tensor(
            actual_image_transform_matrix, dtype=torch.float64, device=self.device
        ).unsqueeze(0)  # (1, 3, 224, 224)
        actual_img_t = torch.as_tensor(
            actual_image_matrix, dtype=torch.float64, device=self.device
        ).unsqueeze(0)  # (1, 3, 224, 224)

        last_adv_u8 = None

        # Convert and evaluate candidates in ordered GPU batches using the loaded model.
        with torch.no_grad():
            for start_idx in range(0, self.max_iter, self.eval_batch_size):
                end_idx = min(start_idx + self.eval_batch_size, self.max_iter)
                alphas = self._all_alphas[start_idx:end_idx]

                # Preserve the original update and channel clipping.
                adv_batch = images + alphas * grad_sign
                delta = adv_batch - images
                adv_batch = torch.clamp(images + delta, min=self._min_vals, max=self._max_vals)

                # Match the original NumPy float64 comparisons and float32 inverse normalization.
                adv_f64 = adv_batch.to(torch.float64)
                denorm_scaled = (adv_batch * self._std_f32 + self._mean_f32) * 255.0

                adv_pixels = torch.where(
                    adv_f64 > actual_transform_t,
                    torch.ceil(denorm_scaled).to(torch.float64),
                    torch.where(
                        adv_f64 < actual_transform_t,
                        torch.floor(denorm_scaled).to(torch.float64),
                        actual_img_t,
                    ),
                )
                adv_u8 = torch.clamp(adv_pixels, 0.0, 255.0).to(torch.uint8)

                # Match PIL conversion, the no-op 224 x 224 resize, ToTensor, and normalization.
                model_input = (adv_u8.to(torch.float32) / 255.0 - self._mean_f32) / self._std_f32

                logits = self.get_logits(model_input)
                preds = torch.argmax(logits, dim=1)

                success_indices = torch.nonzero(preds != orig_label, as_tuple=False)
                if success_indices.numel() > 0:
                    first_idx = success_indices[0].item()
                    if self.verbose:
                        print(f"Attack succeeded at iteration {start_idx + first_idx + 1}")
                    return adv_u8[first_idx].cpu().numpy()

                last_adv_u8 = adv_u8[-1]

        print(f"Attack failed after {self.max_iter} iterations.")
        return last_adv_u8.cpu().numpy()


# ==============================================================================
# 3. Main Pipeline (from fgsm attack.py)
# ==============================================================================
def sort_func(file_name):
    digits = "".join(filter(str.isdigit, file_name))
    return int(digits) if digits else 0


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # PER RUN: Verify the budget and step size against the recorded experiment.
    degree = 32  # Budget setting used to derive the candidate iteration limit.
    iteration_step_size = 0.001  # Increment between candidate step sizes.
    max_num_iterative = int(degree / 255 * (2.4285 - (-2.0357)) / iteration_step_size)
    print(f"max_num_iterative: {max_num_iterative}")

    # Local paths for this run. Replace each placeholder before running.
    # Use a separate output directory for each method and model.
    folder_path = r"……"  # Input directory containing the original experiment images.
    save_path_for_adversarial_samples = r"……"  # Output directory for generated images. Change it for each run.
    weights_path = r"……"  # Checkpoint file for the selected model. Change it when switching models.
    json_absolute_path = r"……"  # Class-index JSON file mapping class IDs to labels.

    os.makedirs(save_path_for_adversarial_samples, exist_ok=True)

    assert os.path.exists(weights_path), f"file: '{weights_path}' does not exist."
    assert os.path.exists(json_absolute_path), f"file: '{json_absolute_path}' does not exist."

    with open(json_absolute_path, "r", encoding="utf-8") as f:
        _ = json.load(f)

    # Load the model and initialize the attack once, outside the image loop.
    # PER RUN (model changes): Update this constructor, its torchvision import, and weights_path together.
    model = alexnet(num_classes=1000).to(device)  # ImageNet class count.
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    atk = FGSM(
        model,
        alpha=iteration_step_size,
        max_iter=max_num_iterative,
        eval_batch_size=64,  # Lower the batch size if GPU memory is limited.
        verbose=False,
    )

    # Select images that do not already have a generated output.
    original_images = set(os.listdir(folder_path))
    adversarial_images = set(os.listdir(save_path_for_adversarial_samples))
    images_to_process = sorted(original_images - adversarial_images, key=sort_func)
    print(f"Total images to process: {len(images_to_process)}")

    mean_np = np.array([0.485, 0.456, 0.406], dtype=np.float64).reshape(3, 1, 1)
    std_np = np.array([0.229, 0.224, 0.225], dtype=np.float64).reshape(3, 1, 1)

    t0 = time.time()
    for idx, file_name in enumerate(images_to_process, 1):
        image_path = os.path.join(folder_path, file_name)
        assert os.path.exists(image_path), f"file: '{image_path}' does not exist."

        # Open each image only once.
        with Image.open(image_path) as raw_img:
            raw_rgb = raw_img.convert("RGB")
            # Preserve the original preprocessing for the initial prediction (bilinear resize).
            img_for_label = data_transform(raw_rgb).unsqueeze(0).to(device)
            # Preserve the separate PIL resize used to prepare the image array and input tensor.
            resized_rgb = raw_rgb.resize((224, 224))

        actual_image = np.array(resized_rgb)  # (224, 224, 3), uint8
        actual_image_matrix = np.transpose(actual_image, (2, 0, 1)).astype(np.float64)
        actual_image_transform_matrix = ((actual_image_matrix / 255.0) - mean_np) / std_np

        image_tensor = data_transform(resized_rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_for_label).squeeze(0)
            top1_label = torch.argmax(output).unsqueeze(0)

        adv_image = atk(image_tensor, top1_label, actual_image_transform_matrix, actual_image_matrix)

        # Convert the uint8 array from CHW to HWC and save it.
        image_rgb = np.transpose(adv_image, (1, 2, 0)).astype(np.uint8)
        new_image_path = os.path.join(save_path_for_adversarial_samples, str(file_name))
        Image.fromarray(image_rgb).save(new_image_path)

        if idx % 50 == 0 or idx == len(images_to_process):
            elapsed = time.time() - t0
            print(f"[{idx}/{len(images_to_process)}] {file_name} | elapsed: {elapsed:.2f}s ({idx / elapsed:.2f} img/s)")


if __name__ == "__main__":
    main()