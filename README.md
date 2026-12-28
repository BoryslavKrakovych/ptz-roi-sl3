# ROI transfer for PTZ cameras with a homography pose graph on SL(3)

Regions of interest (ROIs) are drawn once and then transferred to every frame while the camera pans, tilts
and zooms. Keyframes are the vertices of a graph, homographies between them are the edges, and loop edges
are added when the camera returns to a known view. The graph is optimized on SL(3) with a robust loss.

## Contents

| Path | Content |
|---|---|
| `src/ptz_roi/backend/sl3_posegraph.py` | SL(3) maps, pose graph, robust optimization |
| `src/ptz_roi/frontend/frontend_tracker.py` | ORB tracking, keyframes, loop search |
| `src/ptz_roi/frontend/line_features.py` | refinement of homographies with line segments |
| `src/ptz_roi/eval/ssptz/` | virtual PTZ camera, compared schemes, metrics, statistics |
| `src/ptz_roi/eval/eval_ablation_v2.py` | evaluation on the real video |
| `eval/return_gt.json` | manual annotation: 8 ground points in the initial frame and 8 frames after return |
| `results/` | aggregated results as CSV |

Code comments are in Ukrainian.

## Installation

```bash
pip install -e ".[test]"
python -m pytest
```

Python 3.12+. The experiments used OpenCV 4.13.0; other versions can give slightly different numbers.

## Source video

The video is not included because of its license. It is available on YouTube:
[BLK-HDPTZ12 PTZ Security Camera Car Park Surveillance](https://www.youtube.com/watch?v=BFRzSUmPlK0)
(Security Cameras Direct, 2013). The code expects a 1920x1080 file at `frontend/video.mp4`.
Tests that need the video are skipped without it.

## Running

```bash
python -m ptz_roi.eval.run_ssptz_benchmark --preset smoke            # short check
python -m ptz_roi.eval.run_ssptz_benchmark --preset mvp --workers 6  # virtual-camera benchmark, takes hours
python -m ptz_roi.eval.eval_ablation_v2                              # real video
```

## License

MIT, see `LICENSE`. The license does not cover the source video.
