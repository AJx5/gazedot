import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gazedot import calibrate as cal  # noqa: E402
from gazedot.geometry import angles, direction, from_view, gaze_angles, screen_point, to_view, view_rotation  # noqa: E402
from gazedot.model import GazeNet  # noqa: E402
from gazedot.render import PERSON, PHOTO, degrade, render, standardise  # noqa: E402
from gazedot.world import batch, people, place, screen_targets, shoot, take  # noqa: E402

G = lambda s=0: torch.Generator().manual_seed(s)
MID = {k: torch.tensor([(a + b) / 2]) for k, (a, b) in {**PERSON, **PHOTO}.items()}


def dark_centre(img, frac=0.02):
    """Centre of mass of the darkest pixels inside the middle of the patch: the pupil."""
    c = img[0, 8:30, 10:50]
    m = (c <= c.flatten().kthvalue(int(frac * c.numel())).values).float()
    v, u = torch.meshgrid(torch.arange(22.), torch.arange(40.), indexing="ij")
    return float((u * m).sum() / m.sum()), float((v * m).sum() / m.sum())


class Geometry(unittest.TestCase):
    def test_screen_and_angle_are_inverses(self):
        g = G(); E, _ = place(500, g); t = screen_targets(500, g)
        self.assertLess(float((screen_point(E, gaze_angles(E, t)) - t).abs().max()), 1e-3)

    def test_view_frame_is_a_rotation_and_points_at_the_eye(self):
        E, _ = place(50, G()); R = view_rotation(E)
        torch.testing.assert_close(R @ R.transpose(1, 2), torch.eye(3).expand(50, 3, 3), atol=1e-5, rtol=0)
        torch.testing.assert_close(torch.linalg.det(R), torch.ones(50))
        torch.testing.assert_close(to_view(E, E)[:, :2], torch.zeros(50, 2), atol=1e-4, rtol=0)
        torch.testing.assert_close(from_view(to_view(E, E), E), E)

    def test_signs(self):
        E = torch.tensor([[0., 0., 60.]])
        # Looking at the screen's right (from the person's side) is image-left: negative yaw. Lower is positive pitch.
        a = gaze_angles(E, torch.tensor([[10., 15.]]))
        self.assertLess(float(a[0, 0]), 0); self.assertGreater(float(a[0, 1]), 0)
        self.assertAlmostEqual(float(gaze_angles(E, torch.zeros(1, 2)).abs().sum()), 0, places=5)

    def test_angles_roundtrip(self):
        a = torch.tensor([[0.3, -0.2], [-0.5, 0.4]])
        torch.testing.assert_close(angles(direction(a)), a)


class Render(unittest.TestCase):
    def shot(self, yaw=0., pitch=0., hy=0., hp=0., **kw):
        p = {**MID, "glint": torch.zeros(1), "brow": torch.zeros(1), "jx": torch.zeros(1), "lid_up": torch.tensor([7.]), "lid_lo": torch.tensor([4.]), "lash": torch.zeros(1), "iris_lum": torch.tensor([.4]), "skin": torch.tensor([.6]), **kw}
        return render(p, torch.tensor([[yaw, pitch]]), torch.tensor([[hy, hp]]))

    def test_pupil_moves_the_way_the_eye_turns(self):
        x0, y0 = dark_centre(self.shot())
        self.assertGreater(dark_centre(self.shot(yaw=.3))[0], x0 + 2)
        self.assertLess(dark_centre(self.shot(yaw=-.3))[0], x0 - 2)
        self.assertGreater(dark_centre(self.shot(pitch=.2))[1], y0 + 1)

    def test_pupil_displacement_matches_sphere(self):
        # 60 pixels span 48 mm, and the iris centre moves by ball * sin(yaw).
        for a in (.15, .3):
            d = dark_centre(self.shot(yaw=a))[0] - dark_centre(self.shot())[0]
            self.assertAlmostEqual(d, 12.1 * math.sin(a) * 60 / 48, delta=0.7)

    def test_upper_lid_follows_the_eye_down(self):
        edge = lambda im: int(((im[0, :, 30] - im[0, 0, 30]).abs() > .1).float().argmax())   # first row that is not skin
        flat = dict(crease=torch.zeros(1), shade_y=torch.zeros(1))
        self.assertGreater(edge(self.shot(pitch=.35, **flat)), edge(self.shot(**flat)) + 1)

    def test_standardise_removes_exposure(self):
        im = self.shot(yaw=.1)
        torch.testing.assert_close(standardise(im * .5 + .2), standardise(im), atol=2e-2, rtol=0.02)

    def test_everything_finite(self):
        b = batch(300, G(5))
        self.assertTrue(all(torch.isfinite(v).all() for v in b.values()))


class Calibration(unittest.TestCase):
    def setUp(self):
        g = G(1); self.E, _ = place(200, g, still=True); self.t = screen_targets(200, g)
        self.true = gaze_angles(self.E, self.t)

    def test_undoes_a_personal_offset_from_one_dot(self):
        off = torch.tensor([.09, -.03])
        W = cal.fit(self.true[:5] - off, self.E[:5], self.t[:5])
        W1 = cal.fit((self.true - off)[:1].repeat(5, 1), self.E[:1].repeat(5, 1), self.t[:1].repeat(5, 1))
        for w in (W, W1):
            self.assertLess(float((cal.point(w, self.true - off, self.E) - self.t).norm(dim=1).mean()), 0.15)

    def test_correction_survives_moving_but_pixels_do_not(self):
        off = torch.tensor([.09, -.03]); W = cal.fit(self.true - off, self.E, self.t)
        E2, _ = place(200, G(9)); t2 = screen_targets(200, G(8))
        self.assertLess(float((cal.point(W, gaze_angles(E2, t2) - off, E2) - t2).norm(dim=1).mean()), 0.5)

    def test_pixel_ridge_learns_its_own_frames(self):
        g = G(4); P = take(people(1, g), torch.zeros(200, dtype=torch.long))
        E, h = place(200, g, still=True)
        s = shoot(P, E, h, self.t, g)
        M = cal.fit_pixels(s["eyes"][:150], self.t[:150])
        got = (cal.point_pixels(M, s["eyes"][150:]) - self.t[150:]).norm(dim=1).mean()
        guess = (self.t[:150].mean(0) - self.t[150:]).norm(dim=1).mean()
        self.assertLess(float(got), 0.7 * float(guess))


class Net(unittest.TestCase):
    def test_ablations_ignore_what_they_should(self):
        b = batch(4, G())
        n = GazeNet(use_pose=False); torch.testing.assert_close(n(b["eyes"], b["pose"]), n(b["eyes"], b["pose"] + 1))
        n = GazeNet(eyes=1); e = b["eyes"].clone(); e[:, 1] = 0
        torch.testing.assert_close(n(b["eyes"], b["pose"]), n(e, b["pose"]))

    def test_trained_model_beats_guessing(self):
        f = Path(__file__).resolve().parent.parent / "models" / "gaze.pt"
        if not f.exists():
            self.skipTest("train first")
        n = GazeNet(); n.load_state_dict(torch.load(f)["net"])
        b = batch(500, G(77))
        with torch.no_grad():
            err = (n(b["eyes"], b["pose"]) - b["label"]).norm(dim=1).mean()
        self.assertLess(float(err), 0.4 * float((b["label"] - b["label"].mean(0)).norm(dim=1).mean()))


if __name__ == "__main__":
    unittest.main()
