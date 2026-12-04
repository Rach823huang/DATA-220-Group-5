"""CIFAR-style ResNet-18: 3x3 stem (stride 1), no max-pool, 10-way head (~11.17M params)."""
import torch.nn as nn
import torchvision


def resnet18_cifar(num_classes=10):
    m = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    import torch
    m = resnet18_cifar()
    print(f"params: {count_params(m):,}")
    print("output shape:", tuple(m(torch.randn(8, 3, 32, 32)).shape))
