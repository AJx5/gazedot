# gazedot: A Webcam Gaze Tracker Trained on Rendered Eyes

## Author & Context

**Author:** Antonio Joseph III
**Context:** Independent AI Engineering Project (2026), built with Claude Code as an AI pair programmer
**Tools:** Python, PyTorch, JavaScript, MediaPipe Face Mesh
**Inspired by:** *Eye Tracking for Everyone* (Krafka et al., MIT CSAIL and others, CVPR 2016)

## Abstract

gazedot estimates where on a screen a person is looking from an ordinary webcam. An 80,226-parameter network, trained only on rendered eyes, predicts the gaze angle, and exact geometry converts it to a screen point. On 200 simulated people it had never seen, the average error was 2.36 cm without calibration and 1.68 cm after nine calibration dots. When the head then moved, the error was 1.87 cm, against 6.81 cm for a pixel-regression baseline. It has not been measured on real people yet; the live page measures its own error for each user.

## Motivation & Problem Statement

Gaze control helps people who can't use a mouse and helps designers see what draws the eye, but trackers usually need special hardware or large sets of private photos. The question here is how far a small network can get with no photo of a real person at all, and how much of the remaining error is anatomy that only calibration can fix.

## Objectives

- Render eye images with exact gaze labels and enough variety to train on.
- Train a small two-eye network in the spirit of iTracker.
- Add a short calibration and test it honestly, including after the head moves.
- Run everything in the browser, on the device.

## Background

iTracker feeds two eye crops, a face crop and a face position grid to a large CNN that outputs centimeters. Wood et al. showed that rendered eyes can train gaze models. The visible axis of the eye differs from the line of sight by angle kappa, about 5 degrees and different in each person, which limits any method without calibration.

## Methodology / Design Approach

### Renderer
Each pixel's ray meets a spherical eyeball. The hit point decides between skin, lid, sclera, iris and pupil. The upper lid follows the eye down, as real lids do. Images are then blurred, given glasses in a quarter of cases, re-exposed and made noisy.

### Simulated setup
A 14-inch laptop with the camera on top, heads 42 to 75 cm away and up to 20 degrees turned. Distance estimates carry a 6% error per person and head pose a 3 degree bias, as a webcam page would have.

### Network and training
A three-layer CNN shared by both eyes, 64 features per eye, then a layer that adds head pose. 2,500 steps of 192 new people each, AdamW with cosine decay, 14 minutes on a CPU.

### Calibration
Ridge regression of the angle error on [1, yaw, pitch]: six numbers. With one dot it reduces to an offset.

### Evaluation
200 new people, 12 frames per dot, 40 test points each, single frames without smoothing. The baseline follows WebGazer: ridge regression from two 10 × 6 eye images to the screen.

## Results

| Dots | gazedot (cm) | gazedot, head moved | Pixels only | Pixels only, head moved |
|---|---|---|---|---|
| 0 | 2.36 | 2.48 |  |  |
| 1 | 1.88 | 2.04 |  |  |
| 5 | 1.69 | 1.89 | 4.36 | 7.62 |
| **9** | 1.68 | 1.87 | 3.90 | 6.81 |
| 16 | 1.67 | 1.87 | 3.55 | 6.35 |

With one eye removed the uncalibrated error is 3.15 cm. Removing head pose changes almost nothing (2.38 cm). All 14 unit tests pass, and the browser version matches PyTorch.

## Discussion

Calibration removes the part of the error that was never in the picture, about 29% of it; the rest is mostly noise in single frames, which averaging over a fixation would reduce. Fixing the angle and not the screen point is what makes the correction last when the person moves. Head pose was expected to matter and did not, because the crops already show it. The main weakness is the gap between rendered and real eyes: these numbers show that the method works on its own terms, not that it reaches the same accuracy on real faces. For scale, iTracker reports 1.71 cm on phones without calibration, on real photos.

## Ethics

Gaze shows attention, so the same code could be used to monitor people. What it can't do: it is
not accurate enough to judge whether someone was paying attention, and it has not been tested on
real people, so its errors may be worse for some faces, eye shapes or glasses than for others.
Who could misuse it: anyone watching students, workers or customers without their say. What limits
that: it runs only on the device in front of the person, starts only when they press a button, shows
the eye crops it uses, and never saves or sends video. Use it on yourself or on people who agreed.

## Conclusion

A tiny network, exact geometry and six calibration numbers make a working gaze tracker without anyone's photos. The next step is to measure it on consenting people and to train on MPIIGaze to close the gap to real eyes.

## Credits & Resources

- K. Krafka et al., *Eye Tracking for Everyone*, CVPR (2016).
- E. Wood et al., *Rendering of Eyes for Eye-Shape Registration and Gaze Estimation*, ICCV (2015).
- A. Papoutsaki et al., *WebGazer: Scalable Webcam Eye Tracking Using User Interactions*, IJCAI (2016).
- X. Zhang et al., *Appearance-Based Gaze Estimation in the Wild*, CVPR (2015): MPIIGaze, not used yet.
- MediaPipe Face Mesh (Google, Apache 2.0).
- Development: built with Claude Code (Anthropic) as an AI pair programmer.

## GitHub Repository

Not pushed yet. Planned: github.com/AJx5/gazedot
