"""Render grayscale eye patches from an explicit 3D model, so every label is known exactly.

One pixel at a time: shoot a parallel ray, hit the eyeball (a sphere), and ask whether the hit point
lies between the eyelids and how far it is from the centre of the iris. Everything is a smooth
function of the parameters, vectorised over a batch. demo/eye.js is a line-by-line port.

The canonical eye has its outer corner on the left. The other eye is rendered as this one with
yaw signs flipped, which is also how real crops are fed to the network (mirrored).
"""
import math

import torch

H, W = 36, 60
HALF = 24.0                     # half the patch width in mm when the head faces the camera (corners at +-15)

# name: (low, high) for sampling an identity / a photo. Lengths in mm, angles in radians, luminance 0..1
PERSON = dict(lid_up=(3.6, 7.2), lid_lo=(1.6, 4.0), peak=(-3.0, 3.0), tilt=(-1.8, 1.8), ball=(11.6, 12.6), depth=(6.5, 9.0),
              iris=(5.6, 6.3), skin=(0.18, 0.85), sclera=(0.72, 0.95), iris_lum=(0.08, 0.50), lash=(0.15, 0.85),
              crease=(0.0, 0.5), crease_y=(1.6, 4.0), brow=(0.0, 0.8), brow_y=(7.0, 14.0), follow=(0.35, 0.75))
PHOTO = dict(pupil=(1.2, 3.0), shade_x=(-0.35, 0.35), shade_y=(-0.25, 0.25), light_x=(-0.5, 0.5), light_y=(-0.6, 0.5),
             glint=(0.0, 0.9), shadow=(0.1, 0.5), jx=(-1.2, 1.2), jy=(-1.2, 1.2), scale=(0.93, 1.07), roll=(-0.07, 0.07))
NAMES = list(PERSON) + list(PHOTO)


def uniform(ranges, shape, gen):
    return {k: lo + (hi - lo) * torch.rand(shape, generator=gen) for k, (lo, hi) in ranges.items()}


def pixel_grid():
    v, u = torch.meshgrid((torch.arange(H) + 0.5) / H * 2 - 1, (torch.arange(W) + 0.5) / W * 2 - 1, indexing="ij")
    return u, v * H / W


def render(p, gaze, head):
    """p: dict of (N,) tensors named as above. gaze: optic axis angles (N, 2). head: (N, 2) yaw, pitch.
    Both in the view frame. Returns luminance (N, 36, 60), before blur and noise."""
    e = {k: v[:, None, None] for k, v in p.items()}
    u0, v0 = pixel_grid()
    hy, hp = head[:, 0, None, None], head[:, 1, None, None]
    cy, sy, cp, sp = torch.cos(hy), torch.sin(hy), torch.cos(hp), torch.sin(hp)
    # Patch placement: centred between the eye corners, sized by their distance, slightly off as real landmarks are.
    s = HALF * cy * e["scale"]
    c, r = torch.cos(e["roll"]), torch.sin(e["roll"])
    u = s * (u0 * c - v0 * r) + e["jx"]
    v = s * (u0 * r + v0 * c) + e["jy"]
    # Head axes in the view frame; w points at the camera.
    X = (cy, 0 * cy, -sy)
    Z = (sy * cp, sp, cy * cp)
    Y = (-sy * sp, cp, -cy * sp)
    C = [-e["depth"] * z for z in Z]                       # eyeball centre, behind the corner plane
    du, dv = u - C[0], v - C[1]
    dw = torch.sqrt((e["ball"] ** 2 - du ** 2 - dv ** 2).clamp(min=1e-6))
    w = C[2] + dw
    x = u * X[0] + w * X[2]                                # hit point in head coordinates
    y = u * Y[0] + v * Y[1] + w * Y[2]
    ga, gb = gaze[:, 0, None, None], gaze[:, 1, None, None]
    g = (torch.sin(ga) * torch.cos(gb), torch.sin(gb), torch.cos(ga) * torch.cos(gb))
    down = g[0] * Y[0] + g[1] * Y[1] + g[2] * Y[2]         # how far down the eye points relative to the head

    # Eyelids: arches between the corners; the upper one follows the eye down.
    q = (x + e["peak"] * (1 - (x / 15) ** 2).clamp(min=0)) / 15
    arch = (1 - q.abs().clamp(max=1) ** 2.2).clamp(min=0)
    base = e["tilt"] * x / 15
    top = base - (e["lid_up"] - e["follow"] * e["ball"] * down).clamp(0.6, 9.5) * arch
    bot = base + (e["lid_lo"] + 0.25 * e["ball"] * down).clamp(0.6, 5.0) * arch
    opening = torch.sigmoid((y - top) / 0.35) * torch.sigmoid((bot - y) / 0.35) * torch.sigmoid((15 - x.abs()) / 0.5)

    # Eyeball: sclera, iris, pupil, and the reflection of the light on the cornea.
    cosang = ((du * g[0] + dv * g[1] + dw * g[2]) / e["ball"]).clamp(-1, 1)
    rho = torch.where(cosang > 0, e["ball"] * torch.sqrt((1 - cosang ** 2).clamp(min=1e-8)), torch.full_like(cosang, 20.0))
    iris = torch.sigmoid((e["iris"] - rho) / 0.35)
    pupil = torch.sigmoid((e["pupil"] - rho) / 0.3)
    limbus = 1 - 0.45 * torch.exp(-((rho - e["iris"] + 0.4) / 0.7) ** 2)
    sclera = e["sclera"] * (0.62 + 0.38 * dw / e["ball"]) * (1 - 0.18 * torch.sigmoid((x.abs() - 12.5) / 0.8))
    ball = sclera * (1 - iris) + iris * e["iris_lum"] * (0.8 + 0.4 * rho / e["iris"]) * limbus * (1 - pupil) + iris * pupil * 0.03
    ball = ball * (1 - e["shadow"] * torch.exp(-((y - top) / 1.6).clamp(min=0)))
    gx, gy = C[0] + 5.6 * g[0] + 7.8 * e["light_x"] / 2, C[1] + 5.6 * g[1] + 7.8 * e["light_y"] / 2
    ball = ball + e["glint"] * torch.exp(-((u - gx) ** 2 + (v - gy) ** 2) / 0.9)

    # Skin around it: crease, lashes, brow.
    skin = e["skin"] * (1 - e["crease"] * torch.exp(-((y - top + e["crease_y"]) / 0.7) ** 2) * arch)
    skin = skin * (1 - 0.15 * torch.sigmoid((x - 16) / 2))                       # side of the nose
    skin = skin * (1 - e["brow"] * torch.sigmoid((1.9 - (y + e["brow_y"] + 0.05 * (x + 4) ** 2 / 4).abs()) / 0.5))
    lashes = 1 - e["lash"] * torch.exp(-((y - top + 0.3) / 0.65) ** 2) * (arch > 0) - 0.35 * e["lash"] * torch.exp(-((y - bot - 0.2) / 0.5) ** 2) * (arch > 0)
    img = (opening * ball + (1 - opening) * skin) * lashes.clamp(min=0.05)
    return (img * (1 + e["shade_x"] * u0 + e["shade_y"] * v0 * 1.6)).clamp(0, 1.3)


def degrade(img, gen, strength=1.0):
    """What a webcam does to it: glasses, soft focus, uneven exposure, sensor noise."""
    N = len(img)
    r = lambda lo, hi: (lo + (hi - lo) * torch.rand(N, 1, 1, generator=gen))
    u, v = pixel_grid()
    # A quarter of the people wear glasses: a frame line and sometimes a glare patch.
    has = (torch.rand(N, 1, 1, generator=gen) < 0.25 * strength).float()
    d = ((u - r(-.15, .15)).abs() / r(.75, 1.0)) ** 4 + ((v - r(-.05, .15)).abs() / r(.42, .6)) ** 4
    img = img * (1 - has * r(0.2, 0.9) * torch.exp(-((d - 1) / 0.25) ** 2))
    glare = torch.exp(-(((u - r(-.8, .8)) / r(.08, .3)) ** 2 + ((v - r(-.5, .5)) / r(.05, .2)) ** 2))
    img = img + has * (torch.rand(N, 1, 1, generator=gen) < 0.4).float() * r(0.1, 0.6) * glare
    # Blur: mix the sharp image with one and two passes of a small box-like kernel.
    k = torch.tensor([1., 2., 3., 2., 1.]); k = (k[:, None] * k[None] / 81)[None, None]
    b1 = torch.nn.functional.conv2d(torch.nn.functional.pad(img[:, None], (2, 2, 2, 2), "replicate"), k)
    b2 = torch.nn.functional.conv2d(torch.nn.functional.pad(b1, (2, 2, 2, 2), "replicate"), k)
    a = r(0, 2 * strength)
    img = torch.where(a < 1, (1 - a) * img + a * b1[:, 0], (2 - a) * b1[:, 0] + (a - 1) * b2[:, 0])
    img = (img.clamp(0, 1) ** r(0.6, 1.6)) * r(0.5, 1.15) + r(-0.03, 0.12)
    return (img + r(0.0, 0.03 * strength) * torch.randn(img.shape, generator=gen)).clamp(0, 1)


def standardise(img):
    """Zero mean, unit variance per patch: brightness and contrast carry no gaze information."""
    m, s = img.mean((-1, -2), keepdim=True), img.std((-1, -2), keepdim=True)
    return (img - m) / (s + 1e-3)
