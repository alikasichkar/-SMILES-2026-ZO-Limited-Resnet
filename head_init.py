import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# CIFAR100 normalization constants
CIFAR_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR_STD  = (0.2675, 0.2565, 0.2761)

# Number of training samples drawn per class (must fit the 8192 sample budget)
K = 81


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize along the last dimension."""
    return x / (x.norm(dim=-1, keepdim=True) + 1e-12)


def _build_balanced_subset(dataset, n_classes: int, k: int):
    """Select the first k examples from each class (deterministic)."""
    indices = []
    counter = [0] * n_classes
    for idx, label in enumerate(dataset.targets):
        if counter[label] < k:
            indices.append(idx)
            counter[label] += 1
        if all(c == k for c in counter):
            break
    missing = [c for c, cnt in enumerate(counter) if cnt < k]
    if missing:
        raise RuntimeError(f"Not enough samples for classes {missing}")
    return Subset(dataset, indices)


def init_last_layer(layer: nn.Linear) -> None:
    """Fill the given linear layer with normalized class prototypes.

    The prototypes are computed by averaging L2-normalized features from a
    balanced subset of CIFAR100 training images using the pretrained ResNet18
    backbone. After averaging, the class vectors are normalized again.
    """
    torch.manual_seed(42)

    n_classes = layer.out_features        # 100
    feat_dim  = layer.in_features         # 512
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = "./data"

    # ---- Build data loader for balanced subset -------------------------------
    transform = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
    ])

    full_train = datasets.CIFAR100(
        root=data_root, train=True, download=True, transform=transform
    )
    subset = _build_balanced_subset(full_train, n_classes=n_classes, k=K)
    loader = DataLoader(
        subset, batch_size=256, shuffle=False, num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # ---- Feature extractor (backbone only) -----------------------------------
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.to(device)
    backbone.eval()

    print(
        f"[head_init] Extracting features from {len(subset)} images "
        f"({K}/class) ..."
    )

    # Collect all features and labels
    all_feats, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(loader, desc="  Forward pass", leave=False):
            imgs = imgs.to(device)
            feats = backbone(imgs)                  # [B, 512]
            feats = _normalize(feats)               # per‑image L2
            all_feats.append(feats.cpu())
            all_labels.append(lbls)

    all_feats  = torch.cat(all_feats, dim=0)        # [8100, 512]
    all_labels = torch.cat(all_labels, dim=0)        # [8100]

    # ---- Per‑class prototype computation ------------------------------------
    prototypes = torch.zeros(n_classes, feat_dim)
    for c in range(n_classes):
        mask    = (all_labels == c)
        class_feats = all_feats[mask]                # [K, 512]
        # Average and normalize
        proto = class_feats.mean(dim=0)
        prototypes[c] = _normalize(proto)

    # ---- Copy to the head layer ---------------------------------------------
    with torch.no_grad():
        layer.weight.copy_(prototypes.to(
            device=layer.weight.device, dtype=layer.weight.dtype
        ))
        if layer.bias is not None:
            layer.bias.zero_()