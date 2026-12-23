"""Measure error in centimetres on 200 simulated people the network has never seen. Under a minute.

    python3 evaluate.py            # writes results/eval.json
"""
import json
import math
from multiprocessing import get_context
from pathlib import Path

import torch

from gazedot import calibrate as cal
from gazedot.model import GazeNet
from gazedot.world import SCREEN_H, SCREEN_W, TOP, people, place, screen_targets, shoot, take

HERE = Path(__file__).parent
PEOPLE, FRAMES, TESTS = 200, 12, 40


def load(name):
    c = torch.load(HERE / "models" / f"{name}.pt")
    net = GazeNet(use_pose=c["use_pose"], eyes=c["eyes"]); net.load_state_dict(c["net"])
    return net.eval()


def dots(k):
    g = {1: ([.5], [.5]), 9: ([.08, .5, .92],) * 2, 16: ([.06, .35, .65, .94],) * 2}
    xy = [(.08, .08), (.92, .08), (.5, .5), (.08, .92), (.92, .92)] if k == 5 else [(x, y) for y in g[k][1] for x in g[k][0]]
    return torch.tensor([[(x - .5) * SCREEN_W, TOP + y * SCREEN_H] for x, y in xy])


@torch.no_grad()
def some(ids):
    """Errors for the people numbered in ids; each person has their own random seed, so the split doesn't matter."""
    torch.set_num_threads(1)
    nets = {n: load(n) for n in ("gaze", "one_eye", "no_pose") if (HERE / "models" / f"{n}.pt").exists()}
    P = people(PEOPLE, torch.Generator().manual_seed(2026))
    err = {}
    add = lambda key, p, t: err.setdefault(key, []).append((p - t).norm(dim=1).mean())
    for i in ids:
        gen = torch.Generator().manual_seed(10_000 + i)
        E, head = place(16 * FRAMES + TESTS, gen, still=True)
        n = len(E)
        t = torch.cat([dots(16).repeat_interleave(FRAMES, 0), screen_targets(TESTS, gen)])
        s = shoot(take(P, torch.full((n,), i)), E, head, t, gen)
        Em, hm = place(TESTS, gen)                                   # later: moved to other places
        moved = shoot(take(P, torch.full((TESTS,), i)), Em, hm, screen_targets(TESTS, gen), gen)
        test = slice(n - TESTS, n)
        add("centre", torch.tensor([[0., TOP + SCREEN_H / 2]]), t[test])
        pred = {k: net(s["eyes"], s["pose"]) for k, net in nets.items()}
        pm = nets["gaze"](moved["eyes"], moved["pose"])
        for k in (0, 1, 5, 9, 16):
            if k:                                                    # a separate short recording for each pattern
                dk = dots(k).repeat_interleave(FRAMES, 0)
                c = shoot(take(P, torch.full((len(dk),), i)), E[:len(dk)], head[:len(dk)], dk, gen)
            for name, net in nets.items():
                W = cal.fit(net(c["eyes"], c["pose"]), c["E"], dk) if k else None
                add(f"{name}/{k}", cal.point(W, pred[name][test], s["E"][test]), t[test])
                if name == "gaze":
                    add(f"moved/{k}", cal.point(W, pm, moved["E"]), moved["target"])
            if k > 1:
                M = cal.fit_pixels(c["eyes"], dk)
                add(f"pixels/{k}", cal.point_pixels(M, s["eyes"][test]), t[test])
                add(f"pixels_moved/{k}", cal.point_pixels(M, moved["eyes"]), moved["target"])
    return {k: torch.stack(v).tolist() for k, v in err.items()}


def run():
    with get_context("spawn").Pool(4) as pool:
        parts = pool.map(some, [list(range(k, PEOPLE, 4)) for k in range(4)])
    err = {k: sum((p[k] for p in parts), []) for k in parts[0]}
    out = {}
    for k, v in err.items():
        v = torch.tensor(v)
        out[k] = {"cm": round(float(v.mean()), 3), "se": round(float(v.std() / math.sqrt(len(v))), 3),
                  "median": round(float(v.median()), 3), "p90": round(float(v.quantile(.9)), 3)}
    return out


if __name__ == "__main__":
    r = run()
    for k, v in r.items():
        print(f"{k:18} {v['cm']:6.2f} cm +- {v['se']:.2f}   median {v['median']:.2f}  p90 {v['p90']:.2f}")
    (HERE / "results" / "eval.json").write_text(json.dumps({"people": PEOPLE, "frames_per_dot": FRAMES, "test_points": TESTS,
                                                            "screen_cm": [SCREEN_W, SCREEN_H], "error": r}, indent=1))
