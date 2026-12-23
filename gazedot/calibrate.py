"""Personal calibration: look at a few dots, fit six numbers.

The correction is made to the gaze *angle*, not to the screen point, because that is where the
personal error lives (angle kappa). So it still holds after the head has moved.
"""
import torch

from .geometry import gaze_angles, screen_point


def _features(a):
    return torch.cat([torch.ones_like(a[:, :1]), a], 1)


def fit(pred, E, dots, ridge=0.02):
    """pred: network angles (n, 2). E: eye positions. dots: the screen points looked at (cm).
    Ridge regression of the angle error on [1, yaw, pitch]. The penalty is on the slopes only, so
    a single dot gives a pure offset and more dots unlock scale and skew."""
    X, Y = _features(pred), gaze_angles(E, dots) - pred
    R = torch.diag(torch.tensor([1e-9, ridge, ridge], dtype=X.dtype)) * len(X)
    return torch.linalg.solve(X.T @ X + R, X.T @ Y)


def apply(W, pred):
    return pred if W is None else pred + _features(pred) @ W


def point(W, pred, E):
    return screen_point(E, apply(W, pred))


# The classic alternative (WebGazer, Papoutsaki et al. 2016): no training data at all, just ridge
# regression from a tiny grayscale eye image to the screen point, fitted on this person's dots.
def pixels(eyes):
    """Two 6 x 10 thumbnails as 120 features."""
    return torch.nn.functional.adaptive_avg_pool2d(eyes, (6, 10)).flatten(1)


def fit_pixels(eyes, dots, ridge=3.0):
    X = pixels(eyes); mx, my = X.mean(0), dots.mean(0)
    K = (X - mx) @ (X - mx).T                                # solve in the dual: few frames, many features
    A = torch.linalg.solve(K + ridge * torch.eye(len(X)), dots - my)
    return mx, my, (X - mx).T @ A


def point_pixels(M, eyes):
    mx, my, B = M
    return my + (pixels(eyes) - mx) @ B
