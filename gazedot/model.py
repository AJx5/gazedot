"""The network: one small CNN reads each eye, a second stage combines them with the head pose."""
import torch
from torch import nn


class GazeNet(nn.Module):
    """iTracker's idea at a hundredth of its size: shared weights for both eyes, late fusion.

    iTracker outputs centimetres and has to learn the camera geometry from a face crop and a grid.
    Here the network outputs an angle and geometry.py does the rest exactly.
    """
    def __init__(self, width=16, use_pose=True, eyes=2):
        super().__init__()
        w = width
        self.use_pose, self.eyes = use_pose, eyes
        self.conv = nn.Sequential(
            nn.Conv2d(1, w, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),            # 18 x 30
            nn.Conv2d(w, 2 * w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),        # 9 x 15
            nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))    # 4 x 7
        self.eye = nn.Linear(2 * w * 4 * 7, 64)
        self.mix = nn.Linear(64 * eyes + 2, 64)
        self.out = nn.Linear(64, 2)

    def forward(self, eyes, pose):
        f = [torch.relu(self.eye(self.conv(eyes[:, i:i + 1]).flatten(1))) for i in range(self.eyes)]
        pose = pose * 3 if self.use_pose else pose * 0
        return self.out(torch.relu(self.mix(torch.cat(f + [pose], 1)))) * 0.3
