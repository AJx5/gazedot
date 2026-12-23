"""Angles, rays and the screen.

Camera frame, in cm: x to the right in the (unmirrored) image, y down, z away from the camera and
towards the person. The camera sits in the middle of the screen's top edge and the screen is the
plane z = 0. The person faces the camera, so the image's right is the screen's left:
screen_x = -camera_x (cm from the middle), screen_y = camera_y (cm below the camera).

A direction (yaw a, pitch b) is the unit vector (sin a cos b, sin b, -cos a cos b): zero looks
straight along the line of sight towards the camera, positive yaw is image-right, positive pitch down.
"""
import torch


def direction(a):
    """(..., 2) yaw/pitch in radians to unit vectors (..., 3)."""
    y, p = a[..., 0], a[..., 1]
    return torch.stack([torch.sin(y) * torch.cos(p), torch.sin(p), -torch.cos(y) * torch.cos(p)], -1)


def angles(v):
    v = v / v.norm(dim=-1, keepdim=True)
    return torch.stack([torch.atan2(v[..., 0], -v[..., 2]), torch.asin(v[..., 1].clamp(-1, 1))], -1)


def view_rotation(E):
    """Rows are the axes of the frame looking from the camera straight at a point E (..., 3).

    An eye off to one side is seen from an angle. Working in this frame removes that angle, so the
    network only has to read the eye itself.
    """
    z = E / E.norm(dim=-1, keepdim=True)
    up = torch.zeros_like(E); up[..., 1] = 1
    x = torch.linalg.cross(up, z); x = x / x.norm(dim=-1, keepdim=True)
    return torch.stack([x, torch.linalg.cross(z, x), z], -2)


def to_view(v, E):
    return (view_rotation(E) @ v[..., None])[..., 0]


def from_view(v, E):
    return (view_rotation(E).transpose(-1, -2) @ v[..., None])[..., 0]


def gaze_angles(E, screen):
    """View-frame angles of someone with eyes at E looking at screen point (x, y) in cm."""
    T = torch.stack([-screen[..., 0], screen[..., 1], torch.zeros_like(screen[..., 0])], -1)
    return angles(to_view(T - E, E))


def screen_point(E, ang):
    """Follow the gaze ray from E to the screen plane. Inverse of gaze_angles."""
    g = from_view(direction(ang), E)
    t = E[..., 2] / (-g[..., 2]).clamp(min=0.05)
    P = E + g * t[..., None]
    return torch.stack([-P[..., 0], P[..., 1]], -1)
