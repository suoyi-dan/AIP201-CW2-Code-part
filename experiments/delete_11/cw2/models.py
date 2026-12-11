"""Explicit ResNet-18 implementation; no pretrained weights in ScratchResNet18."""
import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + identity)


class ScratchResNet18(nn.Module):
    """Standard [2,2,2,2] BasicBlock layout, implemented with course idioms."""
    def __init__(self, num_classes=37):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._stage(64, 64, 1)
        self.layer2 = self._stage(64, 128, 2)
        self.layer3 = self._stage(128, 256, 2)
        self.layer4 = self._stage(256, 512, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _stage(in_channels, channels, stride):
        return nn.Sequential(BasicBlock(in_channels, channels, stride),
                             BasicBlock(channels, channels))

    def feature_maps(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))  # (N,64,56,56)
        x = self.layer1(x)                                  # (N,64,56,56)
        x = self.layer2(x)                                  # (N,128,28,28)
        x = self.layer3(x)                                  # (N,256,14,14)
        return self.layer4(x)                               # (N,512,7,7)

    def forward(self, x):
        x = self.feature_maps(x)
        x = self.avgpool(x).flatten(1)                      # (N,512)
        return self.fc(x)                                   # (N,37), logits


class FrozenResNet18(ScratchResNet18):
    def __init__(self, num_classes=37):
        super().__init__(num_classes)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith('fc.'))
        self.train(False)

    def train(self, mode=True):
        # requires_grad alone does not freeze BatchNorm running statistics.
        super().train(False)
        self.fc.train(mode)
        return self


def make_model(method, pretrained_path=None):
    if method == 'scratch':
        return ScratchResNet18()
    if method != 'frozen':
        raise ValueError('method must be scratch or frozen')
    model = FrozenResNet18()
    if pretrained_path is not None:
        state = torch.load(pretrained_path, map_location='cpu', weights_only=True)
        # Load all backbone tensors strictly; only the original 1000-class head is replaced.
        state = {key: value for key, value in state.items() if not key.startswith('fc.')}
        result = model.load_state_dict(state, strict=False)
        assert set(result.missing_keys) == {'fc.weight', 'fc.bias'}
        assert not result.unexpected_keys
    return model
