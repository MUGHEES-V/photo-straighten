# photo-straighten

Read how many degrees a photo of a building or a room is tilted, and turn it level.

![Three tilted photos read and turned level; then a house read as +23.0 when it was +9, turned too far](media/clip.gif)

Made by [`tools/clip.py`](tools/clip.py) from the model's readings of the photos of `tools/demo.py`, tilted by the
angles added there. Each photo is turned level in steps by the tool's own correction. The three that are read right,
then the worst miss; the other miss is in the picture below. The pace is set for reading.

![Three photos tilted by a known angle, and the same photos turned level by the model](media/works.jpg)

A DINOv2 model with a head of 101 angle bins reads the tilt of a photo within -25 to +25 degrees. On photos from the
same source as its training pictures, turned by random known angles, it is within 1 degree for 86.5 per cent of 2,000
photos (mean error 0.55 degrees, `results/heldout.json`). On photos from other sources it is much less reliable, and
on York Urban DB a classical line detector with no training beat it. The command line `straighten` reads the tilt with
the model run by ONNX Runtime on the processor (about 40 ms for the network), turns the photo level and cuts the largest
rectangle with no empty corner.

## Results

All figures come from one held-out run on 17 December 2026, made after the settings were frozen. The marks were
written first, in [PROTOCOL.md](PROTOCOL.md). Of nine marks, three were met and six were missed. Errors are in
degrees and are over pictures: York has 102 photos turned four times each, so 408 pictures.

Two kinds of test photo. **Same source** are Places365 photos, which I split off from the training photos by a hash of
their id; they are turned by a random angle that I add, so the true tilt is the angle added, on the assumption that the
photo was level. **Different source** are York Urban DB (102 calibrated photos of rooms and streets) and SUN RGB-D
(793 Kinect photos of rooms). For these the tilt of the photo itself is known independently of my pipeline, from
the database's hand-labelled vanishing points (York) or from the camera's gravity direction (SUN RGB-D). Turned by a
random angle, the true tilt is the angle added plus the measured tilt of the photo.

Places test photos turned by a random angle (n = 2000)

| Method | Mean error | Median error | Within 1 degree | Within 5 degrees |
|---|---|---|---|---|
| Do nothing (answer 0) | 12.42 | 12.32 | 3.1% | 19.9% |
| Line directions, no training | 2.56 | 1.01 | 49.7% | 88.3% |
| ResNet-18 | 0.48 | 0.38 | 90.2% | 100.0% |
| DINOv2 ViT-S, quarter of the photos | 1.27 | 0.73 | 62.5% | 97.0% |
| DINOv2 ViT-S, half of the photos | 0.70 | 0.47 | 79.7% | 99.4% |
| DINOv2 ViT-S, all photos | 0.55 | 0.40 | 86.5% | 99.9% |

York photos turned by a random angle (n = 408)

| Method | Mean error | Median error | Within 1 degree | Within 5 degrees |
|---|---|---|---|---|
| Do nothing (answer 0) | 10.05 | 10.12 | 3.7% | 23.8% |
| Line directions, no training | 0.84 | 0.38 | 75.7% | 98.3% |
| ResNet-18 | 2.81 | 1.14 | 45.1% | 90.2% |
| DINOv2 ViT-S, quarter of the photos | 0.46 | 0.34 | 89.2% | 100.0% |
| DINOv2 ViT-S, half of the photos | 0.72 | 0.49 | 78.9% | 99.5% |
| DINOv2 ViT-S, all photos | 1.61 | 0.80 | 55.6% | 92.2% |

SUN RGB-D photos turned by a random angle (n = 793)

| Method | Mean error | Median error | Within 1 degree | Within 5 degrees |
|---|---|---|---|---|
| Do nothing (answer 0) | 10.06 | 9.50 | 4.4% | 25.9% |
| Line directions, no training | 4.75 | 3.00 | 19.4% | 71.5% |
| ResNet-18 | 6.85 | 4.22 | 12.6% | 57.5% |
| DINOv2 ViT-S, quarter of the photos | 3.41 | 2.55 | 21.7% | 79.9% |
| DINOv2 ViT-S, half of the photos | 3.57 | 2.63 | 20.6% | 77.8% |
| DINOv2 ViT-S, all photos | 4.38 | 3.07 | 16.5% | 69.5% |

**Same source, the network wins by a long way.** The line baseline is within 1 degree for half the photos and has
outliers of up to 47 degrees. The CNN is slightly better than the transformer here (0.48 against 0.55). **On independent
photos the picture changes.** On York a line detector with no training has a mean error of 0.84, better than the
transformer trained on all the photos (1.61) and the CNN (2.81). The transformer trained on a quarter of the photos has
0.46; I saw that after the run, and it was not chosen on the tuning side. On SUN RGB-D nothing works well: the best is 3.41.

![A tilted house photo read as tilted 23 degrees when it was 9, and a facade read as 3 when it was 6](media/misses.jpg)

### Photos that are already level

Mean error in degrees, with the photos as they are and with the measured tilt taken out (n in brackets).

| Method | york natural (102) | york level (102) | sun natural (793) | sun level (793) |
|---|---|---|---|---|
| Do nothing (answer 0) | 0.62 | 0.00 | 0.51 | 0.00 |
| Line directions, no training | 0.79 | 0.69 | 4.61 | 4.44 |
| ResNet-18 | 3.11 | 2.69 | 6.85 | 7.08 |
| DINOv2 ViT-S, quarter of the photos | 0.43 | 0.43 | 3.48 | 3.45 |
| DINOv2 ViT-S, half of the photos | 0.92 | 0.86 | 3.83 | 3.80 |
| DINOv2 ViT-S, all photos | 1.81 | 1.69 | 5.15 | 5.15 |

On York as it is, the true tilt is small (median 0.52 degrees, largest 4.0), so doing nothing has a mean error of
0.62. Only the quarter model (0.43) beats that. On York photos that I made level by the measured tilt, the transformer trained on all the photos has a median answer of
0.60 degrees, and 36.3 per cent of the answers are more than 1 degree from level (63.7 per cent within 1 degree). It would turn
a level photo. The command line leaves a photo alone below 0.3 degrees, but that does not
cover this. The kept SUN RGB-D photos have a measured tilt of at most 10 degrees (see the limits).

### Does the model read the marks that turning leaves?

Turning a picture leaves blur, a crop shape and a turned JPEG block grid, which have nothing to do with tilt. Every
picture goes through one warp at one scale, level ones included, and the same cut at every angle, then through JPEG
(`straighten/view.py`). Two checks, on random texture with no structure and on level photos by two routes (change in degrees):

| Method | Noise: correlation of answer with angle | Noise: mean absolute answer | Level photos: change between two paths |
|---|---|---|---|
| Line directions, no training | +0.026 | 11.02 | 1.61 |
| ResNet-18 | +0.012 | 18.16 | 0.31 |
| DINOv2 ViT-S, quarter of the photos | -0.006 | 9.11 | 0.28 |
| DINOv2 ViT-S, half of the photos | -0.048 | 12.67 | 0.35 |
| DINOv2 ViT-S, all photos | -0.004 | 12.12 | 0.33 |

The answer does not follow the angle on texture (correlation within 0.05 of zero) and moves by about 0.3 degrees
between the two routes. That is a check of those marks, not proof that nothing else is read: see the limits.

### Size and speed

| Model | File size | Median time for one photo on the processor | Difference from PyTorch |
|---|---|---|---|
| ResNet-18 | 44.9 MB | 3 ms | 6.7e-06 |
| DINOv2 ViT-S, all photos | 88.8 MB | 41 ms | 8.1e-06 |
| DINOv2 ViT-S, half of the photos | 88.8 MB | 42 ms | 7.6e-06 |
| DINOv2 ViT-S, quarter of the photos | 88.8 MB | 31 ms | 3.6e-06 |

Median of 30 runs on one photo, on this PC's processor (AMD, all cores), while other jobs were also running.

### Marks

| Mark, set before the run | Result | Figures |
|---|---|---|
| 1. same-source error at most 1.0 degree | met | 0.55 |
| 2. different-source error at most 2.0 degrees | **missed** | York 1.61, SUN RGB-D 4.38 |
| 3. network beats line baseline on all three | **missed** | 0.55 against 2.56, 1.61 against 0.84, 4.38 against 4.75 |
| 4. transformer beats CNN on all three | **missed** | 0.55 against 0.48, 1.61 against 2.81, 4.38 against 6.85 |
| 5. shares within 1 and 5 degrees | **missed** | same source 86.5% and 99.9%; within 5: York 92.2%, SUN RGB-D 69.5% |
| 6. level photos left alone, and better than doing nothing on York as it is | **missed** | median answer York 0.60, SUN RGB-D 3.65; York as it is 1.81 against 0.62 |
| 7. not reading artefacts | met | correlation -0.004, change 0.33 |
| 8. more photos help: all photos at least 10 per cent lower error than a quarter on each set, half in between | **missed** | 1.27 / 0.70 / 0.55, 0.46 / 0.72 / 1.61, 3.41 / 3.57 / 4.38 |
| 9. speed and agreement | met | 0.041 s, difference 8.1e-06 |

## What the misses are, and what I do not know

**More photos made the model worse on other sources.** On photos of the same source the error falls as the training
set grows, from 1.27 to 0.70 to 0.55 for a quarter, a half and all of the 41,205 photos (same steps every time, one
seed). On York it rises, 0.46, 0.72, 1.61, and on SUN RGB-D 3.41, 3.57, 4.38. The error of the full model on York is
mostly a few photos it gets very wrong: its median is 0.80 degrees and its mean 1.61. 23 of the 408 pictures, from 17
photos, are more than 6 degrees off (up to 16), and 21 of those 23 come from photos whose own tilt is under 1.3 degrees. So "more training photos from one source improve the model"
is true here for that source and not for the two others I could test on. I do not know why. I looked for one cause and
did not find it: on the tuning photos, blurring the source (a Gaussian of 0.9 pixels) made every model worse, about
equally, and shrinking and enlarging it made them worse by less, which does not point to the block grid of the 256 px
source files alone (`tools/diagnose.py`, `results/diagnosis.json`). Other candidates I did not test: the Places
photos are squeezed to squares, their scenes are not those of the other two sets (York has long corridors and strong
perspective), and a model fitted to 41,205 photos can learn a prior over how Places photographers tilt.

**The transformer did not beat the CNN on same-source error** (0.55 against 0.48), and the CNN was far worse on York
(2.81). With one seed each I cannot say that the same-source gap is real.

**SUN RGB-D is hard for everything.** On its level photos the transformer's median answer is 3.65 degrees away from
level. These are low-resolution, dim Kinect pictures, often looking down at tables. I do not know how much of the error is
the photos and how much the truth. The tilt is from the camera's tilt matrix; I could not verify how it was made, and
its sign is not verified either. Photos with a measured tilt of more than 10 degrees (29 of 354 in the training shard I
looked at) are left out.

**The marks were hard, and I did not move them.** Marks 2 to 6 and 8 were missed. Mark 6 (leave level photos alone) is
missed by the transformer trained on all the photos, 0.60 degrees at the median on York photos made level, against 0.32
for the quarter model and 0.29 for the line baseline.

## Limits

- The training photos are 256 px Places365 pictures cut to 196 px. A 1 degree tilt moves the end of a 100 pixel
  edge by 1.7 pixels, so readings below a degree rest on very little. I did not try a higher resolution.
- The same-source figure is measured on photos made the same way as the training ones, with the angle I added as
  the truth. It cannot show how a photo that was not level to begin with is read, and the sources are not level:
  the true tilt of a Places photo is not known. Near duplicates between the two sides were not looked for.
- One seed for every model. Ceilings: 3 GPU hours in total, about 1.5 spent.
- What DINOv2 and ImageNet saw in training is not documented in a way I can check, so "held out" means held out from
  my training and my settings.
- The view path (`straighten/view.py`) was designed so that level and turned pictures look alike. The check above
  is on random texture and on one change of route. A residual cue, for example a sharpness that differs a little
  between level and turned pictures, may remain. The model could still use cues from the Places photos that I did not
  think of, and the York result is consistent with that.
- The demonstration pictures assume the original photo is level. I did not measure it. A leftover of 1 or 2 degrees on
  one picture may be the photo's own tilt.

## Use

The command line needs the ONNX model. It is not in the repo or a release: the training photos are Places365 pictures,
provided for research and education, so I do not publish weights trained on them. To make it, about 25 minutes on a
GPU (`build_cache.py` reads over the network any Places shard that `fetch.py` did not download):

```
pip install -e ".[train]"
python tools/fetch.py --out RAW --york --sun 1 2
python tools/build_cache.py --raw RAW --out CACHE
python tools/train.py --kind vit --cache CACHE --out RUN/vit
python tools/export_onnx.py --kind vit --weights RUN/vit/model.pt --out tilt.onnx
```

```
pip install -e .
straighten photo.jpg --model tilt.onnx --out level.jpg
straighten photo.jpg --model tilt.onnx --out level.jpg --angle -4.5      # turn by a tilt you give
```

The command reads the tilt, turns the photo by the opposite angle with Lanczos resampling and cuts the largest centred
rectangle of the same shape with no empty corner (`--no-crop` fills the corners by reflection). Exit codes: 0 done, 1
a file or argument problem, 2 when the answer is at the edge of the range of -25 to 25 degrees, which means the photo may
be tilted further, and nothing is written unless `--force` is given. Below 0.3 degrees the photo is copied as it is.

```python
import cv2
from straighten.onnx_model import Tilt
from straighten.crop import straighten

rgb = cv2.imread("photo.jpg")[:, :, ::-1].copy()
reading = Tilt("tilt.onnx").read(rgb)           # tilt in degrees, confidence, at_limit
level = straighten(rgb, reading.tilt)
```

Tilt is positive when the photo has been turned anticlockwise as displayed, so that verticals lean to the left at the top.

## How it works

1. **Training pictures** (`straighten/view.py`, `tools/train.py`). An upright photo is turned by a random known angle (half
   uniform over -25 to 25, half around 0 with a spread of 4 degrees) by one affine warp, made at twice the size and shrunk
   by averaging, with a random shift of a fraction of a pixel. The cut is the same square of 196 px at every angle,
   the largest that stays inside the source at 25 degrees, so there is no empty corner and no change of scale. Then JPEG at a random
   quality. Level photos take exactly the same path.
2. **Network** (`straighten/nets.py`). DINOv2 ViT-S/14, its class token joined with the mean of the patch tokens, a linear
   head of 101 scores for bins of half a degree from -25 to 25. The ResNet-18 baseline has the same head and the same training.
3. **Label.** A bell of 1 degree around the true angle over the bins, so a near miss costs less than a far one.
4. **Reading.** The mean over the bins within a window of the most likely one; the window is chosen on the tuning photos.
5. **Baseline** (`straighten/lines.py`). LSD line segments; nearly vertical ones vote for the tilt that would
   straighten them, weighted by length. The peak of the votes is the answer.
6. **Turning level** (`straighten/crop.py`). Rotate by the opposite angle, cut the largest rectangle of the original shape
   that fits inside.

## Tests

```
pip install -e ".[dev]"
python -m pytest
python tools/mutants.py      # breaks the code in 43 ways and checks that the tests notice each one
```

The tests use drawn pictures and tiny unpretrained networks, so they need no download and no GPU.

To repeat the measurements: `tools/fetch.py`, `tools/build_cache.py`, `tools/york_roll.py`, `tools/train.py` for the four
networks (`--fraction 0.25`, `0.5`), `tools/export_onnx.py`, `tools/tune.py`, `tools/evaluate.py` and `tools/tables.py`.

## What was run, December 2026

- 78 tests, and 43 of 43 deliberate mistakes caught, on Windows with Python 3.12, and the same on GitHub's Linux machines
  with Python 3.11 and 3.13 ([run 50097220135](https://github.com/MUGHEES-V/photo-straighten/actions/runs/50097220135),
  17 December 2026).
- Four trainings of 12,000 steps of 128 pictures, one seed each (`results/training/`), the longest 20 minutes on an RTX 5080.
- Tuning on 998 Places photos (`results/tuning.json`), a rehearsal of the whole evaluation on the tuning side
  (`results/rehearsal.json`), and one held-out run (`results/heldout.json`).
- After that run, a look at whether the network depends on the block grid of the source photos (`results/diagnosis.json`).
- `tools/demo.py` for the pictures above, with `results/demo.json` holding the readings of all four networks. The five
  photos are listed in the script, and each goes into "works" or "misses" by whether the reading is within 2.5 degrees.
- The command line by hand, on two pictures made the way `demo.py` makes them: `grey-a` turned by +13 read +13.98 (the
  demo read +13.83 from the same photo), and `frame-a`, a photo of kitchen shelves that is not in the demo, turned by
  +6 read +13.44, a miss of more than 7 degrees.

Not run: a second seed, a higher input resolution, any change of training to improve the York result, a test
on photos taken with a spirit level, and a measured test of the command line on full-size photos.

## Where this comes from

I worked on reading the tilt of property photos for a property-media platform. This is a rebuild written from scratch
on public data. It has no code, pictures or figures from that work.

## Credits

- Training and same-source test photos: [Places365](http://places2.csail.mit.edu/), Zhou, Lapedriza, Khosla, Oliva and
  Torralba, "Places: A 10 million Image Database for Scene Recognition". The download page says the data is provided for
  academic research and education purposes. I read the 256 px training pictures from a Hugging Face copy
  ([ljnlonoljpiljm/places365-256px](https://huggingface.co/datasets/ljnlonoljpiljm/places365-256px), no licence stated there),
  90 of 365 categories, 500 photos each. None of its pixels is in this repo.
- [York Urban Line Segment Database](https://www.elderlab.yorku.ca/resources/york-urban-line-segment-database-information/),
  Denis, Elder and Estrada, "Efficient Edge-Based Methods for Estimating Manhattan Frames in Urban Imagery", ECCV 2008.
  The page states no licence, only a request to cite. No pixels in this repo.
- [SUN RGB-D](https://rgbd.cs.princeton.edu/), Song, Lichtenberg and Xiao, CVPR 2015, with its parts from NYU Depth v2
  (Silberman, Hoiem, Kohli and Fergus) and B3DO (Janoch et al.). The page states no licence. I read a Hugging Face copy
  ([dronefreak/SUN-RGBD](https://huggingface.co/datasets/dronefreak/SUN-RGBD), licence marked "other"). No pixels in this repo.
- DINOv2: Oquab et al., code and weights under Apache 2.0, read as [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small)
  (licence tag apache-2.0). ResNet-18 from torchvision, ImageNet weights; I did not verify the terms of those weights.
- Line segment detector: LSD of von Gioi et al., in OpenCV.
- Photos for the pictures, from Wikimedia Commons, full list in [tools/photos.json](tools/photos.json):
  [Arbury Hall](https://commons.wikimedia.org/wiki/File%3AArbury_Hall_%2834378442995%29.jpg) (`grey-a`) by Elliott Brown, CC BY-SA 2.0;
  `house-a` and `room-c` by w_lemay, CC BY-SA 2.0; `room-d` by Jeremy Levine, CC BY 2.0; `plate-a` by Steffen Mokosch, CC0.
  `media/works.jpg`, `media/misses.jpg` and `media/clip.gif` are changed from these photos (turned, cut, resized,
  recompressed as JPEG or GIF, captions added) and the ones from CC BY-SA photos stay under CC BY-SA 2.0.

The code is under the [MIT licence](LICENSE).
