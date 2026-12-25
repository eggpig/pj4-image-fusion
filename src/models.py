"""D1–D5 share a ResNet-18, aligned feature maps and a 128-D linear head."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


def project(in_channels, out_channels=128):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False),
                         nn.BatchNorm2d(out_channels))


def normalize(x):
    return F.normalize(x.float(), dim=1, eps=1e-8)


def pool(x):
    return x.float().mean((2, 3))


class AFF(nn.Module):
    """A local gate and a global gate jointly decide how much to keep from X."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(project(128, 32), nn.ReLU(), project(32))
        self.context = nn.Sequential(nn.AdaptiveAvgPool2d(1), project(128, 32),
                                     nn.ReLU(), project(32))

    def forward(self, x, y):
        s = x + y
        gate = torch.sigmoid(self.local(s) + self.context(s))
        return gate * x + (1 - gate) * y


class Classifier(nn.Module):
    def __init__(self, method, n_classes):
        super().__init__()
        self.method = method
        net = resnet18(weights=None)
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                  net.layer1, net.layer2, net.layer3)
        self.layer4 = net.layer4
        # Shared modules have identical initialization under the same seed.
        self.deep = project(512)
        self.fc = nn.Linear(128, n_classes)
        if method != 'D1':
            self.middle = project(256)
        if method == 'D3':
            self.aff = AFF()

    def fuse(self, x, y, extras):
        if self.method == 'D1':
            return pool(y)
        if self.method == 'D3':
            return pool(self.aff(x, y))
        if self.method in ('D2', 'D5'):
            avg = (x + y) / 2
            a = normalize(pool(avg))
            if self.method == 'D2':
                return a
        prod = x * y  # Keep spatial correspondence until after multiplication.
        b = normalize(pool(prod))
        if self.method == 'D4':
            return b
        if self.method != 'D5':
            raise ValueError(self.method)
        if extras is not None:
            extras.update(a=a, b=b, A_rms=avg.square().mean(1).sqrt(),
                          B_rms=prod.square().mean(1).sqrt())
        return a + b

    def forward(self, images, extras=None):
        mid = self.body(images)
        low = self.deep(self.layer4(mid))
        y = F.interpolate(low, size=mid.shape[-2:], mode='bilinear', align_corners=False)
        x = self.middle(mid) if self.method != 'D1' else None
        h = normalize(self.fuse(x, y, extras))
        if extras is not None:
            extras['h'] = h
        return self.fc(h)
