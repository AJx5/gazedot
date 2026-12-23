"""Export the trained network for the browser demo and write reference values for tests/test_demo.js.

    python3 demo/build.py && node tests/test_demo.js
"""
import base64
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import load  # noqa: E402
from gazedot import calibrate as cal  # noqa: E402
from gazedot.geometry import gaze_angles, screen_point  # noqa: E402
from gazedot.render import PERSON, PHOTO, render, standardise, uniform  # noqa: E402
from gazedot.world import place, screen_targets  # noqa: E402

net = load("gaze").half().float()                      # what fp16 storage will give the browser
blob, man = b"", []
for k, v in net.state_dict().items():
    blob += v.numpy().astype("<f2").tobytes(); man.append([k, v.numel()])
ev = json.loads((ROOT / "results" / "eval.json").read_text())["error"]
(ROOT / "demo" / "weights.js").write_text(f'const MAN={json.dumps(man)};\nconst BLOB="{base64.b64encode(blob).decode()}";\n'
                                          f"const RANGES={json.dumps({'person': PERSON, 'photo': PHOTO})};\nconst EVAL={json.dumps(ev)};\n")
g = torch.Generator().manual_seed(11); n = 6
p = uniform({**PERSON, **PHOTO}, (n,), g); a = (torch.rand(n, 2, generator=g) - .5) * .8; h = (torch.rand(n, 2, generator=g) - .5) * .6
im = render(p, a, h); E, _ = place(n, g); t = screen_targets(n, g)
with torch.no_grad():
    s = standardise(im); out = net(torch.stack([s, s.roll(1, 0)], 1), h)
W = cal.fit(out, E, t)
L = lambda x: x.tolist()
(ROOT / "tests" / "demo_ref.json").write_text(json.dumps({
    "params": [{k: float(v[i]) for k, v in p.items()} for i in range(n)], "gaze": L(a), "head": L(h),
    "image": [[round(float(v), 5) for v in im[i].flatten()[::37]] for i in range(n)], "net": L(out), "E": L(E), "target": L(t),
    "angles": L(gaze_angles(E, t)), "fit": L(W), "point": L(cal.point(W, out, E))}))
print(len(blob), "bytes of weights")
