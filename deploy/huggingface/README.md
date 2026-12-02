---
title: CRAC Coral Reef Assessment Classifier
emoji: 🪸
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# CRAC: Coral Reef Assessment Classifier

A ResNet-18 convolutional network sorts a reef photograph into healthy, bleached,
dead, or algae-covered, alongside a decade of NOAA Coral Reef Watch thermal-stress
data for the sites CRAC tracks.

Upload a reef photo to classify it, or pick one of the bundled examples.

## How to read the output

The model reports a probability for all four classes, not just the winner. When the
top two are within 4 percent the dashboard says so, because a 40/35 split is not a
confident call and should not be read as one.

A confidence number is not a diagnosis. The model sees colour and texture in a
single frame; it cannot distinguish recent bleaching from a naturally pale species,
or a dead colony from one in shadow.

## What the numbers mean

Trained on the BHD Corals dataset (bleached / healthy / dead):

| label | precision | recall | F1 | test images |
|---|---|---|---|---|
| healthy | 1.000 | 0.969 | 0.984 | 98 |
| bleached | 1.000 | 0.961 | 0.980 | 103 |
| dead | 0.720 | 1.000 | 0.837 | 18 |
| algae_covered | 0.000 | 0.000 | 0.000 | 0 |

Accuracy 96.8 percent, against a 47.0 percent majority-class baseline. Macro-F1 is
0.70, held down by `algae_covered`: the training set contains no such images, so
that class has no support and the model cannot predict it. The `dead` column rests
on 18 test images and is correspondingly noisy.

The train/test split groups near-duplicate frames by perceptual hash, so the same
photograph at two resolutions cannot sit on both sides of the boundary.

Source: https://github.com/Nathan-Dela-Pena/Coral-Reef-Assessment-Classifier-CRAC
