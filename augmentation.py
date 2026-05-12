"""
augmentation.py — Data preprocessing pipelines.
Training pipeline left unchanged (only resize + normalization).
"""

import torchvision.transforms as T

CIFAR_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR_STD  = (0.2675, 0.2565, 0.2761)


def get_transforms(train: bool) -> T.Compose:
    if train:
        # For the final solution we rely on the backbone's robustness;
        # additional augmentation was not found necessary.
        return T.Compose([
            T.Resize(224),
            T.ToTensor(),
            T.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        ])
    else:
        return T.Compose([
            T.Resize(224),
            T.ToTensor(),
            T.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        ])