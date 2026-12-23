# gazedot

**A webcam gaze tracker whose network learned only from eyes drawn in code, plus a nine-dot calibration.**

Two eye crops and a head pose go into an 80,226-parameter network, which outputs the angle of the
gaze. Exact geometry turns that angle into a point on the screen. It follows the idea of MIT's
iTracker (*Eye Tracking for Everyone*, CVPR 2016), at a size that runs in plain JavaScript.

1. **Renderer:** a 3D eye (sphere, iris, pupil, lids that follow the gaze, lashes, glint, skin, brows,
   glasses) drawn at 60 × 36 pixels with exact labels, then blurred and made noisy like a webcam.
2. **Simulated people:** each has their own looks and their own *angle kappa*, the few degrees between
   the pupil's axis and the line of sight.
3. **Network:** one small CNN reads both eyes (the second one mirrored), then a second stage adds head pose.
4. **Calibration:** look at a few dots, fit six numbers. The correction is made to the angle, not the
   screen point, so it still holds after the head moves.
5. **Live page:** MediaPipe Face Mesh finds the eyes, and the page measures its own error on four new dots.

![Rendered training eyes](results/eyes.png)

## Which data it uses

GazeCapture, the dataset behind iTracker, needs a sign-up, so it is not used. MPIIGaze is free to
download for non-commercial research (CC BY-NC-SA 4.0), but the machine this was built on could not
reach its server. So all training and test images here are rendered, by code in this folder, and no
photo of a real person was used.

## Demo

```bash
python3 -m http.server -d demo      # then open http://localhost:8000
```

Move a dot and watch the network follow two rendered eyes, or press **Start my webcam**.

## Results

Average error in cm on a 31 × 19.5 cm laptop screen, for 200 simulated people the network never saw,
one frame at a time. "Moved" means calibrated in one position, then tested with the head elsewhere.

| Dots | gazedot | gazedot, moved | Pixels only | Pixels only, moved |
|---|---|---|---|---|
| 0 | 2.36 | 2.48 |  |  |
| 1 | 1.88 | 2.04 |  |  |
| 5 | 1.69 | 1.89 | 4.36 | 7.62 |
| **9** | 1.68 | 1.87 | 3.90 | 6.81 |
| 16 | 1.67 | 1.87 | 3.55 | 6.35 |

"Pixels only" is the WebGazer approach: ridge regression from a tiny eye image straight to the screen,
fitted on the same dots. Always pointing at the middle of the screen gives 9.88 cm.

- **Calibration cuts the error by 29%.** Kappa differs between people and can't be seen in a picture.
  One dot already takes the error from 2.36 to 1.88 cm, and more than five dots add almost nothing.
  What is left is mostly frame-to-frame noise: blur, glare and imperfect eye crops.
- **Correcting the angle survives movement.** After the head moves, gazedot's error with nine dots is
  1.87 cm. The pixel method's is 6.81 cm.
- **The second eye helps, head pose hardly does.** Without calibration: 2.36 cm with everything, 3.15 cm
  with one eye, 2.38 cm without head pose. With nine dots: 1.68, 2.10 and 1.72 cm. The lids and
  eye corners in the crops already show how the head is turned.

Training took 14 minutes on 2 CPU threads. Every step draws new eyes, so no image repeats.

## Tests

```bash
python3 -m unittest discover -s tests -v
node tests/test_demo.js             # browser code against PyTorch
```

14 tests: the ray to the screen and back, signs of left and right, the pupil moving as far as a sphere
predicts, calibration undoing a known offset, and the correction surviving a move.

## Known limits

- **Not measured on real people yet.** Rendered eyes are easier than real ones. The live page reports
  its own error for whoever tries it, and that is the number to trust. As a first sanity check, on one
  real portrait of someone facing the camera, with the eye corners marked by hand, the network's angle
  came out within about 2° of the camera. One photo is not a measurement.
- The webcam mode assumes a typical lens and the camera in the middle of the screen's top edge.
- Strong side light, very narrow eye openings and thick frames are the likely weak spots.

## Ethics note

Gaze shows attention, so the same code could be used to monitor people. What it can't do: it is
not accurate enough to judge whether someone was paying attention, and it has not been tested on
real people, so its errors may be worse for some faces, eye shapes or glasses than for others.
Who could misuse it: anyone watching students, workers or customers without their say. What limits
that: it runs only on the device in front of the person, starts only when they press a button, shows
the eye crops it uses, and never saves or sends video. Use it on yourself or on people who agreed.

## Credit

- **K. Krafka, A. Khosla, P. Kellnhofer, H. Kannan, S. Bhandarkar, W. Matusik and A. Torralba**, *Eye Tracking for Everyone* (CVPR 2016): the network's idea.
- **E. Wood et al.**, *Rendering of Eyes for Eye-Shape Registration and Gaze Estimation* (ICCV 2015): training on rendered eyes.
- **A. Papoutsaki et al.**, *WebGazer* (IJCAI 2016): the pixel baseline, reimplemented here.
- **MediaPipe Face Mesh** (Google, Apache 2.0): eye positions in the live page, in `demo/face_mesh/`.
- **Development:** built with [Claude Code](https://claude.com/claude-code) (Anthropic) as an AI pair programmer.

## License

MIT, except `demo/face_mesh/` (Apache 2.0). See [LICENSE](LICENSE).
