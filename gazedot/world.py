"""Simulated people at simulated laptops, with the errors a real setup has built in.

Two things make gaze tracking need calibration, and both are here. The eye's line of sight is a few
degrees off the axis you can see through the pupil (angle kappa), by an amount that differs from
person to person. And the camera's focal length and the person's eye spacing are guesses, so
distance is off by a constant factor.
"""
import math

import torch

from .geometry import angles, direction, gaze_angles, to_view
from .render import PERSON, PHOTO, degrade, render, standardise, uniform

DEG = math.pi / 180
SCREEN_W, SCREEN_H, TOP = 31.0, 19.5, 0.8          # a 14-inch laptop, camera 0.8 cm above the picture
IPD = 6.3


def people(n, gen):
    """Fixed traits of n people."""
    p = uniform(PERSON, (n,), gen)
    n_ = lambda *s: torch.randn(*s, generator=gen)
    kappa = torch.stack([(5.0 + 1.6 * n_(n)) * DEG, 1.5 * n_(n) * DEG], -1)      # towards the nose is positive here
    return {"look": p, "kappa": kappa, "kappa_diff": n_(n, 2) * 0.6 * DEG,
            "distance_guess": 1 + 0.06 * n_(n), "pose_bias": n_(n, 2) * 3 * DEG}


def take(P, i):
    return {k: ({a: b[i] for a, b in v.items()} if isinstance(v, dict) else v[i]) for k, v in P.items()}


def place(n, gen, still=False):
    """Where heads are and how they are turned. still=True: small sways around one pose."""
    u = lambda lo, hi, m=n: lo + (hi - lo) * torch.rand(m, generator=gen)
    m = 1 if still else n
    E = torch.stack([u(-8, 8, m), u(-3, 13, m), u(42, 75, m)], -1)
    head = torch.stack([u(-20, 20, m), u(-14, 18, m)], -1) * DEG
    if still:
        E = E * torch.tensor([.6, .8, 1.]) + torch.randn(n, 3, generator=gen) * torch.tensor([.5, .5, 1.0])
        head = head * 0.35 + torch.randn(n, 2, generator=gen) * 2.5 * DEG
    return E, head


def screen_targets(n, gen):
    r = torch.rand(n, 2, generator=gen)
    return torch.stack([(r[:, 0] - .5) * SCREEN_W, TOP + r[:, 1] * SCREEN_H], -1)


def shoot(P, E, head, target, gen, strength=1.0):
    """Photograph person P[i] at E[i] looking at target[i]. Returns what the network may see, plus the label."""
    n = len(E)
    photo = uniform(PHOTO, (n,), gen)
    eyes = []
    for side in (-1, 1):                                    # image-left eye, then image-right eye
        centre = E + torch.tensor([side * IPD / 2, 0., 0.])
        axis = gaze_angles(centre, target)                  # line of sight of this eye
        k = P["kappa"] + side * P["kappa_diff"]
        # The visible axis points further out than the line of sight (kappa is towards the nose).
        optic = axis - torch.stack([-side * k[:, 0], k[:, 1]], -1)
        own = uniform(PHOTO, (n,), gen)
        ph = {**photo, **{q: own[q] for q in ("jx", "jy", "scale", "roll")}}
        # Mirror the image-right eye onto the canonical one (outer corner on the left).
        flip = torch.tensor([1.0 if side < 0 else -1.0, 1.0])
        if side > 0:
            ph = {**ph, "shade_x": -ph["shade_x"], "light_x": -ph["light_x"]}
        eyes.append(render({**P["look"], **ph}, optic * flip, head * flip))
    img = degrade(torch.cat(eyes), gen, strength)
    img = torch.stack(standardise(img).split(n), 1)         # (n, 2, 36, 60)
    pose = head + P["pose_bias"] + torch.randn(n, 2, generator=gen) * 1.5 * DEG
    E_seen = E * P["distance_guess"][:, None]               # the estimate a webcam page would have
    return {"eyes": img, "pose": pose, "E": E_seen, "label": gaze_angles(E, target), "target": target}


def batch(n, gen):
    """Training batch: every row is a new person, pose and target."""
    E, head = place(n, gen)
    # Targets cover more than the screen, so the network is not trained to guess its middle.
    t = screen_targets(n, gen) * torch.tensor([1.35, 1.2])
    return shoot(people(n, gen), E, head, t, gen)
