"""Train on freshly rendered eyes; no image is ever seen twice.

    python3 train.py                                  # the main model
    python3 train.py --name one_eye --eyes 1          # ablations
    python3 train.py --name no_pose --no-pose
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from gazedot.model import GazeNet
from gazedot.world import batch

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gaze")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eyes", type=int, default=2)
    ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    net = GazeNet(use_pose=not a.no_pose, eyes=a.eyes)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    run, log, t = None, [], time.time()
    for s in range(1, a.steps + 1):
        b = batch(a.batch, gen)
        err = net(b["eyes"], b["pose"]) - b["label"]
        loss = torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err), beta=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        deg = float(err.detach().norm(dim=1).mean()) * 180 / math.pi
        run = deg if run is None else 0.98 * run + 0.02 * deg
        if s % 250 == 0 or s == 1:
            log.append({"step": s, "error_deg": round(run, 3), "seconds": round(time.time() - t)})
            print(json.dumps(log[-1]), flush=True)
            torch.save({"net": net.state_dict(), "eyes": a.eyes, "use_pose": not a.no_pose}, HERE / "models" / f"{a.name}.pt")
    (HERE / "results" / f"train_{a.name}.json").write_text(json.dumps({"args": vars(a), "params": sum(p.numel() for p in net.parameters()), "log": log}, indent=1))


if __name__ == "__main__":
    main()
