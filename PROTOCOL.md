# Protocol

Written on 17 December 2026, before any model was trained and before any test picture was run through any model or
baseline. The git history shows the order: this file and the code, then the tuning result, then the held-out run.

## What had been seen before this was written

- The York Urban DB database files (`.mat`), and 40 of its 102 photos with their labelled line segments, to settle
  the sign of the camera frame in the database (see below). No model and no baseline was run on a York photo.
- SUN RGB-D training shard 2 (278 B3DO photos) with the baseline of line directions at its default settings, to see
  whether the gravity tilt can be checked against it. It cannot: those photos are nearly level (mean absolute tilt
  0.10 degrees, largest 5.1) and the baseline's own error is 2.4 degrees, so the check says nothing about the sign.
  The sign of the SUN RGB-D tilt is therefore not verified. If it is wrong, the true tilt of a turned photo is off
  by twice its small natural tilt, which is under 0.3 degrees for most photos.
- Nothing of the Places test split, the SUN RGB-D test shards, or the York photos has been through the networks.

## The task and the numbers it is read in

A model reads the tilt of a photo in degrees, within -25 to +25. Positive means the photo is turned anticlockwise as
displayed. The model is a classification over 101 bins of half a degree, trained with a smooth label (a bell of 1
degree around the true angle, so that a near miss costs less than a far one). The angle is read as the mean over the
bins within a window of the most likely bin.

Input: every picture, in training and in every test, is made by `straighten/view.py` from a 264 x 264 square:
the same affine warp at the same scale for every angle, level ones included, with a random shift of a fraction of a
pixel; a cut of 196 x 196 pixels, which is the largest square that stays inside the source at 25 degrees (so no angle
shows a border); then JPEG compression, so that the block grid is upright in all of them. Why this resolution: the
angle is carried by long straight edges, and a 1 degree tilt moves the end of a 100 pixel edge by 1.7 pixels. At 196
pixels that is readable, at 100 it is not. It is also the limit: the photos are 256 pixels, so sub-degree readings
rest on edges of about 100 pixels. A higher resolution was not tried.

## Data

| What | Where from | Used for | Photos |
|---|---|---|---|
| Upright photos | Places365 training pictures at 256 px, from a Hugging Face copy; 90 of the 365 scene categories (rooms, and buildings seen from outside), 500 photos from each | train, tune and test, split by a hash of the photo's id: 92, 2 and 6 per cent | 41,205 / 998 / 2,740 |
| Different source, indoor and outdoor | York Urban Line Segment Database, 102 photos of 640 x 480, calibrated camera | test only | 102 |
| Different source, indoor | SUN RGB-D, Kinect v1 photos of its NYU and B3DO parts (the camera's own accelerometer gives gravity), test split, shards 1 and 2 | test only | counted in the run |

The Places photos are not guaranteed level, and neither are the photos any other public set holds. So a test made
only from them, turned by known angles, measures how well the model recovers the angle I added. It does not measure
how well it finds the tilt a photo had. That is what the two different-source sets are for.

York: the tilt of each photo is that of the scene's vertical at the centre of the picture, from the database's
hand-labelled vanishing points (`tools/york_roll.py`). It was cross-checked with the labelled vertical segments
alone: 97 per cent within 1 degree of each other, median difference 0.16 degrees. York photos are close to level
already (median absolute tilt 0.52 degrees, largest 4.0). So on the photos as they are, doing nothing scores about
0.6 degrees, and a model has to beat that to be of any use. Turned by known angles, the true tilt is that angle plus
the photo's own.

SUN RGB-D: the tilt of each photo is that of 'up' from the camera's tilt matrix, seen at the centre of the picture.
How the matrix was made for each sensor I could not verify. I use only the Kinect v1 parts, where the sensor has an
accelerometer.

Not shown to the networks in any way: York, SUN RGB-D, the Places test split. The Places split is by photo, so a
photo and its near duplicates may fall on both sides: Places has some near duplicates and I did not look for them.
What DINOv2 was trained on is not documented in a way I can check, and ImageNet (the CNN's start) overlaps with these
scenes. So "held out" means held out from my training and my settings, not from the networks' first training.

## Models and training budget

- `vit`: DINOv2 ViT-S/14 (Apache 2.0), class token joined with the mean of the patch tokens, a linear head of 101 bins.
- `cnn`: torchvision ResNet-18 from ImageNet weights, last layer replaced by 101 bins, trained the same way.
- `lines`: no training. LSD line segments (OpenCV), nearly vertical ones (and horizontal ones with a weight) vote for
  the tilt that would make them straight, weighted by length; the strongest peak wins.
- `do_nothing`: answers 0.

Every network run: 12,000 steps of 128 pictures, AdamW, cosine decay, bfloat16, one seed (0). Every step shows
each photo at a new random angle (half uniform over -25 to 25, half normal around 0 with 4 degrees), a new shift, a new JPEG
quality (60 to 95), and sometimes mirrored. The scaling runs use the first quarter and the first half of one fixed
shuffled order of the training photos, with the same 12,000 steps, so that only the number of different photos
changes. The full run is the `vit` model. Runs: `vit` (41,205 photos), `vit_half` (20,602), `vit_quarter` (10,301),
`cnn` (41,205). The ceiling for the repo is 3 GPU hours including tuning. One seed per run is a limit: a difference
between two models of a few per cent is within what a second seed could change, and I did not measure that.

## Choosing the settings (tuning side only)

On the 998 Places photos of the tune split, each turned by one fixed random angle (`tools/tune.py`): for each network,
the window of bins used to read the answer (0, 2, 4, 8 bins, or all); for the line baseline, the shortest segment
counted (5, 10 or 15 per cent of the picture) and the weight of horizontal segments (0, 0.5 or 1). The lowest mean
absolute error wins. Nothing else is tuned: learning rates, steps and sizes are fixed above. The tune split is also
used to watch the training.

## The held-out run

One run (`tools/evaluate.py`), which writes `results/heldout.json` and refuses to run again. Sets, each picture through
the same path:

- `same_source`: 2,000 Places test photos, one random angle each, uniform in -25 to 25. Truth: the angle added.
- `york_natural`, `sun_natural`: the photos as they are. Truth: the measured tilt.
- `york_turned` (4 random angles in -20 to 20 per photo), `sun_turned` (1 per photo): truth is the angle plus the measured tilt.
- `york_level`, `sun_level`: each photo turned by minus its measured tilt, so that it is level by measurement. Truth 0.
  This is the test of whether straightening a level photo leaves it alone.
- `noise`: 300 pictures of random texture at random angles, no structure. A model that reads artefacts of the turning
  rather than edges would follow the angle.
- `path_switch`: 300 Places test photos, level, through the usual path and through a plain crop with no warp and no JPEG.

## Pass marks

Each is judged for the `vit` model on the sets named, with the thresholds below.

1. Same-source error: mean absolute error on `same_source` at most 1.0 degree.
2. Different-source error: mean absolute error at most 2.0 degrees on `york_turned` and on `sun_turned`.
3. Network against line baseline: `vit` has a lower mean absolute error than `lines` on `same_source`, `york_turned` and `sun_turned`.
4. Transformer against CNN: `vit` has a lower mean absolute error than `cnn` on `same_source`, `york_turned` and `sun_turned`.
5. Shares within 1 and 5 degrees: on `same_source` at least 60 per cent within 1 degree and 95 per cent within 5; on
   `york_turned` and `sun_turned` at least 90 per cent within 5.
6. Level photos left alone: on `york_level` and `sun_level` the median absolute answer is at most 0.5 degrees and at
   least 80 per cent are within 1 degree. In addition, on `york_natural` `vit` has a lower mean absolute error than `do_nothing`
   (reported, and part of this mark).
7. Not reading artefacts: on `noise` the correlation of the answer with the angle is below 0.15 in size, and on
   `path_switch` the answer moves by at most 0.5 degrees on average between the two paths.
8. More photos help: `vit` has at least 10 per cent lower mean absolute error than `vit_quarter` on `same_source`,
   `york_turned` and `sun_turned`, and `vit_half` lies between them on each. Reported either way.
9. Speed: the ONNX model takes at most 0.25 seconds for one photo on this PC's processor, and agrees with PyTorch to 0.001 in its scores.

All figures are over pictures, not photos, where a photo is turned more than once. The run is made once. Whatever it
shows is reported, and no setting is changed afterwards.

## Amendments made before the held-out run

Made on 17 December 2026 after the first networks were trained and run on the tuning side (`results/rehearsal.json`,
tune split of Places and SUN RGB-D training shard 2). No test photo was used.

- SUN RGB-D photos whose measured tilt is more than 10 degrees from level are left out of the SUN sets. In the
  rehearsal, 29 of 354 photos had a measured tilt between 11 and 47 degrees, outside what the model is made for, and
  at least some of them are probably wrong measurements: a steeply downward camera makes the 'up' direction seen in
  the picture unstable. This filter looks at the measured tilt only, not at any answer of a model.
- The rehearsal showed the SUN RGB-D photos are hard for every method: on the 325 kept photos of the training
  shard, as they are, the networks' median error was about 2 degrees against 0.4 on same-source photos, and doing
  nothing had a mean error of 0.18 degrees. This was seen before the marks were frozen and I did not move them.
  Pass mark 2 may well be missed on SUN RGB-D.
- The rehearsal could not settle the sign of the SUN RGB-D tilt, because nearly all photos are level (5th to 95th
  percentile -1.5 to 1.2 degrees). The sign stays unverified. At those sizes a wrong sign changes the true tilt of
  a turned photo by about 2 degrees at the very most for the few photos with a larger tilt, and by under 0.3 for most.
- The rehearsal also gave the first look at the artefact marks (mark 7): on the tune photos the answer on random
  texture did not follow the angle (correlation -0.004 for `vit`, 0.012 for `cnn`) and the answer moved by 0.3
  degrees between the two paths. The held-out run repeats this on other pictures.
- Training: the first attempt at the `vit` run was stopped at step 500 and restarted because it was too slow to fit
  the budget (batches are now sent as bytes and normalised on the GPU). A second attempt stopped at step 2,500 when a
  library fetched a kernel over the network and got an error; training now runs offline and can resume. The `vit`
  run that counts is the third and was made from the start with identical settings.
- The ceiling of 3 GPU hours was met: `cnn` took 15 minutes, each transformer run about 20 to 25 minutes when the card was free.

## After the held-out run

- The held-out run was made once (`results/heldout.json`). Nothing was changed afterwards to improve a figure: no
  retraining, no new settings, no second run. `tools/evaluate.py` refuses to run again.
- Three of nine marks were met (1, 7, 9) and six were missed (2, 3, 4, 5, 6, 8). Mark 5 was met on the same-source
  set and on York, and missed on SUN RGB-D (69.5 per cent within 5 degrees against 90).
- Measured training time: `cnn` 882 s, `vit` 1,172 s, `vit_half` 1,132 s, `vit_quarter` 1,113 s, about 1.2 hours,
  and about 1.5 GPU hours with the aborted attempts. The text above that says "20 to 25 minutes" is about 20 minutes
  in the logs.
- After the run I looked for the reason that more training photos made York and SUN RGB-D worse (`tools/diagnose.py`,
  `results/diagnosis.json`, on the tuning photos only). Blurring the source photos hurt every model, which does not
  point to one cause. The cause is not established. The quarter-data transformer being best on independent photos was
  seen after the run and is not a choice made on the tuning side.
