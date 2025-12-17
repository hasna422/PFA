import torch
import torch.nn as nn
import torch.nn.functional as F

class SegNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1):
        super(SegNet, self).__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(2, 2, return_indices=True)

        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(2, 2, return_indices=True)

        self.dec2 = nn.MaxUnpool2d(2, 2)
        self.dec2_conv = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )
        self.dec1 = nn.MaxUnpool2d(2, 2)
        self.dec1_conv = nn.Sequential(
            nn.Conv2d(64, num_classes, kernel_size=3, padding=1)
        )

    def forward(self, x):
        x1 = self.enc1(x)
        p1, idx1 = self.pool1(x1)
        x2 = self.enc2(p1)
        p2, idx2 = self.pool2(x2)

        u2 = self.dec2(p2, idx2, output_size=x2.size())
        d2 = self.dec2_conv(u2)
        u1 = self.dec1(d2, idx1, output_size=x1.size())
        out = self.dec1_conv(u1)
        return out
