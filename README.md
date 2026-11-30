# Realtime Person Distance Pipeline

Estimates how far away each person is from a live webcam feed, using instance segmentation and monocular depth estimation, frame by frame.

## What it does

Each frame from a live camera is resized and passed through two models: a segmentation model that finds each person and produces a pixel-accurate mask, and a depth estimation model that predicts a per-pixel depth map. For every person, the valid depth pixels inside their mask are collected and their median is taken as that person's distance. The result is drawn onto the frame as a label (e.g. `person: 2.41 m`).

## How it works

1. **Frame capture.** OpenCV (`cv2.VideoCapture`) reads frames from the webcam (`CAMERA_PATH = 0`) and resizes each frame to a fixed target resolution (`FRAME_RATIO = 360`) to reduce inference cost.
2. **Frame skipping.** Only every nth frame (`FRAME_COUNT = 2`) is sent through the models, trading frame rate for speed.
3. **Segmentation.** `yolo26n-seg` runs with `classes=[0]` (people only) and `retina_masks=True`, so masks are returned at full frame resolution.
4. **Depth inference.** `yolo26n-depth` predicts a per-pixel depth map for the same frame.
5. **Per-person distance.** For each mask, depth pixels inside the mask with a valid value (`> 0`) are selected, and their **median** is used as the person's distance. The median keeps background pixels leaking through mask edges and depth outliers from skewing the result.
6. **Annotation.** The distance is drawn above each person's bounding box and the frame is displayed live.

Processing is sequential, with no batching. Segmentation and depth are estimated independently per frame.

> **Note:** this is near-real-time, not hard real-time. Throughput is bound by inference speed, so if the two models run slower than the camera's capture rate, the live preview will lag slightly behind the current frame.


## Tech stack

- Python
- Ultralytics YOLO26 (`yolo26n-seg`, `yolo26n-depth`) for segmentation and depth estimation
- OpenCV for live camera capture, resizing, and annotation

## Setup

Clone the repository:

```bash
git clone https://github.com/MurphyAmos/Realtime-Person-Distance-Pipeline.git
cd Realtime-Person-Distance-Pipeline
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The model weights (`yolo26n-seg.pt` and `yolo26n-depth.pt`) are downloaded automatically by Ultralytics on first run, or you can place them in the project root.

## Usage

```bash
python main.py
```

Configuration lives in `main()`:

```python
def main():
    model_seg = YOLO("yolo26n-seg.pt")
    model_depth = YOLO("yolo26n-depth.pt")

    CAMERA_PATH = 0      # webcam index or video path
    FRAME_COUNT = 2      # process every nth frame
    FRAME_RATIO = 360    # fixed target frame size for inference

    get_person_info(CAMERA_PATH, FRAME_COUNT, FRAME_RATIO, model_seg, model_depth)
```

Increase `FRAME_COUNT` for faster runs at the cost of smoother output. Lower `FRAME_RATIO` to reduce memory use and inference time. Press `q` to quit the live window.

## Known limitations & Next Fixes

- **Depth accuracy depends on the model.** Distances are reported in meters, but they are model estimates, not measurements. Accuracy drops with distance, unusual lighting, and out-of-distribution scenes, and has not been validated against ground truth.
- **Two models per frame.** Running segmentation and depth together roughly doubles inference cost, which can lag on CPU-only machines.
- **Frame-to-frame jitter.** Distances are estimated independently per frame, so labels can flicker without temporal smoothing.
- **Mask/depth misalignment.** Edge pixels of a mask can include background depth, and overlapping people can share pixels. The median reduces but doesn't eliminate this.
- **No person tracking.** Each frame is processed independently, so a person has no persistent ID across frames.
- **No UI.** Settings are changed in code, which is fine for a demo but tedious and error-prone.

## Fixed & Updates

- **Live camera input.** Frames are read directly from a webcam, with processing done frame by frame.
- **Fixed-resolution downscaling.** Frames are resized to a fixed target (`FRAME_RATIO`), keeping memory load consistent regardless of camera resolution.
- **Frame skipping.** Only every nth frame (`FRAME_COUNT`) is processed, speeding up execution at the cost of output frame rate.
- **Robust distance estimate.** Distance uses the median of valid depth pixels inside each person's mask rather than the mean or a single point.

## Motivation

This started as an extension of my [Monocular Depth Video Pipeline](https://github.com/MurphyAmos/Monocular-Depth-Video-Pipeline). After rendering depth-map video from a live camera, the next question was how to make that depth useful, so this project pairs depth with segmentation to answer a concrete question: how far away is each person in the scene?
