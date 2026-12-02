import os
import json
import time
from collections import OrderedDict

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import vit_b_32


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

# This legacy degree value is only used by the commented iteration formula below.
degree = 8

# PER RUN: Verify the step size and iteration limit against the run record.
iteration_step_size = 0.001
# max_num_iterative = int(degree / 255 * (2.4285 - (-2.0357)) / iteration_step_size)
max_num_iterative = 100

# PER RUN (model changes): Update this constructor, its torchvision import, and weights_path together.
model_current = vit_b_32

# Local paths for this run. Replace each placeholder before running.
# Use a separate output directory for each method and model.
folder_path = r"……"  # Input directory containing the original experiment images.
save_path_for_adversarial_samples = r"……"  # Output directory for generated images. Change it for each run.
weights_path = r"……"  # Checkpoint file for the selected model. Change it when switching models.
json_absolute_path = r"……"  # Class-index JSON file mapping class IDs to labels.


# ======================== Base attack class (from attack_3.py) ========================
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
        self.device = next(model.parameters()).device

        self.attack_mode = "default"
        self.supported_mode = ["default"]
        self.targeted = False
        self._target_map_function = None

        self.normalization_used = None
        self._normalization_applied = None
        self._set_auto_normalization_used(model)

        self._model_training = False
        self._batchnorm_training = False
        self._dropout_training = False

    def forward(self, inputs, labels=None, *args, **kwargs):
        raise NotImplementedError

    @wrapper_method
    def _check_inputs(self, images):
        if torch.max(images) > 1 or torch.min(images) < 0:
            raise ValueError(
                "Input must have a range [0, 1] (max: {}, min: {})".format(
                    torch.max(images), torch.min(images)
                )
            )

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
    def _set_auto_normalization_used(self, model):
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
        self._normalization_applied = True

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
        if self.attack_mode == "targeted(label)":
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


# ======================== Cached DCT helpers (from dct.py) ========================
_DCT_WEIGHT_CACHE = {}


def _get_dct_weights(N, dtype, device, inverse=False):
    key = (N, dtype, device, inverse)
    cached = _DCT_WEIGHT_CACHE.get(key)
    if cached is None:
        sign = 1.0 if inverse else -1.0
        k = sign * torch.arange(N, dtype=dtype, device=device)[None, :] * (np.pi / (2 * N))
        cached = (torch.cos(k), torch.sin(k))
        _DCT_WEIGHT_CACHE[key] = cached
    return cached


def dct(x, norm=None):
    x_shape = x.shape
    N = x_shape[-1]
    x = x.contiguous().view(-1, N)

    v = torch.cat([x[:, ::2], x[:, 1::2].flip([1])], dim=1)
    Vc = torch.fft.fft(v)

    W_r, W_i = _get_dct_weights(N, x.dtype, x.device, inverse=False)
    V = Vc.real * W_r - Vc.imag * W_i
    if norm == "ortho":
        V[:, 0] /= np.sqrt(N) * 2
        V[:, 1:] /= np.sqrt(N / 2) * 2

    return 2 * V.view(*x_shape)


def idct(X, norm=None):
    x_shape = X.shape
    N = x_shape[-1]

    X_v = X.contiguous().view(-1, N) / 2
    if norm == "ortho":
        X_v[:, 0] *= np.sqrt(N) * 2
        X_v[:, 1:] *= np.sqrt(N / 2) * 2

    W_r, W_i = _get_dct_weights(N, X.dtype, X.device, inverse=True)

    V_t_r = X_v
    V_t_i = torch.cat([X_v[:, :1] * 0, -X_v.flip([1])[:, :-1]], dim=1)

    V_r = V_t_r * W_r - V_t_i * W_i
    V_i = V_t_r * W_i + V_t_i * W_r

    v = torch.fft.ifft(torch.complex(V_r, V_i))

    if N % 2 == 0:
        v_real = v.real
        half = N // 2
        return torch.stack(
            [v_real[:, :half], v_real.flip([1])[:, :half]], dim=-1
        ).reshape(*x_shape)

    x = v.new_zeros(v.shape)
    x[:, ::2] += v[:, : N - (N // 2)]
    x[:, 1::2] += v.flip([1])[:, : N // 2]
    return x.view(*x_shape).real


def dct_2d(x, norm=None):
    X1 = dct(x, norm=norm)
    X2 = dct(X1.transpose(-1, -2), norm=norm)
    return X2.transpose(-1, -2)


def idct_2d(X, norm=None):
    x1 = idct(X, norm=norm)
    x2 = idct(x1.transpose(-1, -2), norm=norm)
    return x2.transpose(-1, -2)


# ======================== Optimized FSA implementation ========================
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


class MIFGSM(Attack):
    def __init__(self, model, eps=32 / 255, alpha=2 / 255, steps=10, decay=1.0):
        super().__init__("MIFGSM", model)
        self.eps = eps
        self.steps = steps
        self.decay = decay
        self.alpha = alpha
        self.supported_mode = ["default", "targeted"]
        self._loss = nn.CrossEntropyLoss()

    def forward(self, images, labels):
        self._check_inputs(images)

        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)

        if self.targeted:
            target_labels = self.get_target_label(images, labels)

        momentum = torch.zeros_like(images, device=self.device)
        adv_images = images.clone().detach()

        for _ in range(self.steps):
            adv_images.requires_grad_(True)
            outputs = self.get_logits(adv_images)

            cost = -self._loss(outputs, target_labels) if self.targeted else self._loss(outputs, labels)
            grad = torch.autograd.grad(cost, adv_images, retain_graph=False, create_graph=False)[0]

            with torch.no_grad():
                grad = grad / torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True)
                grad = grad + momentum * self.decay
                momentum = grad

                adv_images = adv_images.detach() + self.alpha * grad.sign()
                delta = torch.clamp(adv_images - images, min=-self.eps, max=self.eps)
                adv_images = torch.clamp(images + delta, min=0, max=1)

        return adv_images


class DctMIFGSM(Attack):
    def __init__(self, model, eps=8 / 255, alpha=0.001, steps=10, decay=1.0, inside_sign=False):
        super().__init__("MIFGSM", model)
        self.eps = eps
        self.steps = steps
        self.decay = decay
        self.alpha = alpha
        self.supported_mode = ["default", "targeted"]
        self.inside_sign = inside_sign

        # Preallocate pixel and perturbation bounds for each channel.
        self._img_min = torch.tensor([-2.1179, -2.0357, -1.8044], device=self.device).view(1, 3, 1, 1)
        self._img_max = torch.tensor([2.2489, 2.4285, 2.64], device=self.device).view(1, 3, 1, 1)

        # PER RUN (budget changes): The active per-channel perturbation bound is set here.
        # Current setting: 32.
        self._delta_bound = torch.tensor([0.54784, 0.56000, 0.55744], device=self.device).view(1, 3, 1, 1)

        # # Tampering intensity is 8
        # self._delta_bound = torch.tensor([0.13699, 0.14005, 0.13941], device=self.device).view(1, 3, 1, 1)

        # # Tampering intensity is 6
        # self._delta_bound = torch.tensor([0.10274, 0.10504, 0.10456], device=self.device).view(1, 3, 1, 1)

        # # Tampering intensity is 4
        # self._delta_bound = torch.tensor([0.06849, 0.07002, 0.06970], device=self.device).view(1, 3, 1, 1)

        # # Tampering intensity is 3
        # self._delta_bound = torch.tensor([0.05137, 0.05252, 0.05228], device=self.device).view(1, 3, 1, 1)

        # # Tampering intensity is 2
        # self._delta_bound = torch.tensor([0.03424, 0.03501, 0.03485], device=self.device).view(1, 3, 1, 1)

        # # Tampering intensity is 1
        # self._delta_bound = torch.tensor([0.01712, 0.01750, 0.01742], device=self.device).view(1, 3, 1, 1)

        self._loss = nn.CrossEntropyLoss()

    def forward(self, images, labels, actual_image_transform_matrix, actual_image_matrix):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        true_label = labels.item()

        if self.targeted:
            target_labels = self.get_target_label(images, labels)

        momentum = torch.zeros_like(images, device=self.device)
        adv_images = images.clone().detach()

        for _ in range(self.steps):
            print("Iteration: ", _ + 1)
            # Evaluate the spatial branch and release its graph before the frequency branch.
            adv_images.requires_grad_(True)
            outputs = self.get_logits(adv_images)
            cost = -self._loss(outputs, target_labels) if self.targeted else self._loss(outputs, labels)
            grad = torch.autograd.grad(cost, adv_images, retain_graph=False, create_graph=False)[0]

            # Differentiate with respect to adv_images_dct without building a graph for dct_2d.
            with torch.no_grad():
                adv_images_dct = dct_2d(adv_images.detach())
            adv_images_dct.requires_grad_(True)

            outputs_dct = self.get_logits(idct_2d(adv_images_dct))
            cost_dct = -self._loss(outputs_dct, target_labels) if self.targeted else self._loss(outputs_dct, labels)
            grad_dct = torch.autograd.grad(cost_dct, adv_images_dct, retain_graph=False, create_graph=False)[0]

            with torch.no_grad():
                grad = grad / torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True)
                grad = grad + momentum * self.decay

                if self.inside_sign:
                    grad_dct = grad_dct.sign()
                grad_dct = idct_2d(grad_dct).sign()
                grad = grad * (grad_dct == grad.sign())
                momentum = grad

                adv_images = adv_images.detach() + self.alpha * grad.sign()
                delta = torch.clamp(adv_images - images, min=-self._delta_bound, max=self._delta_bound)
                adv_images = torch.clamp(images + delta, min=self._img_min, max=self._img_max)

            adv_image = con_transform(
                actual_image_transform_matrix,
                adv_images.squeeze(0),
                actual_image_matrix,
            )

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
    assert os.path.exists(weights_path), f"file: '{weights_path}' does not exist."
    os.makedirs(save_path_for_adversarial_samples, exist_ok=True)

    with open(json_absolute_path, "r") as f:
        class_indict = json.load(f)

    # Load the model and initialize the attack once per run.
    model = model_current(num_classes=1000).to(device)  # ImageNet class count.
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    atk = DctMIFGSM(model, decay=1, steps=max_num_iterative, alpha=iteration_step_size)

    file_list = sorted(os.listdir(folder_path), key=sort_func)

    attack_start_time = time.time()

    for file_name in file_list:
        print(file_name)
        image_path = os.path.join(folder_path, file_name)
        assert os.path.exists(image_path), f"file: '{image_path}' dose not exist."

        raw_img = Image.open(image_path)

        # Resize the original image and extract three RGB channels as in the original implementation.
        image_rgb_pil = raw_img.convert("RGB").resize((224, 224))
        actual_image = np.array(image_rgb_pil)
        actual_image_matrix = np.transpose(actual_image, (2, 0, 1)).astype(np.float64)

        actual_image_transform_matrix = np.empty((3, 224, 224), dtype=np.float64)
        actual_image_transform_matrix[0] = ((actual_image_matrix[0] / 255.0) - 0.485) / 0.229
        actual_image_transform_matrix[1] = ((actual_image_matrix[1] / 255.0) - 0.456) / 0.224
        actual_image_transform_matrix[2] = ((actual_image_matrix[2] / 255.0) - 0.406) / 0.225

        image_tensor = data_transform(image_rgb_pil).unsqueeze(0).to(device)

        # Predict the original label using the same preprocessing as the original implementation.
        img_for_pred = data_transform(raw_img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(img_for_pred).squeeze(0)
            top_index = torch.argmax(output).item()

        label = torch.tensor([top_index], device=device)

        adv_image = atk(image_tensor, label, actual_image_transform_matrix, actual_image_matrix)

        image_rgb = np.transpose(adv_image, (1, 2, 0)).astype(np.uint8)
        image_pil = Image.fromarray(image_rgb)
        new_image_path = os.path.join(save_path_for_adversarial_samples, str(file_name))
        image_pil.save(new_image_path)

    attack_time = time.time() - attack_start_time
    print("The attack time is: ", attack_time / 10, "s")