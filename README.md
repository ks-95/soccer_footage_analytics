# Tactical Football Match Analyzer
Minimal CV pipeline using YOLO + ByteTrack for player/ball tracking, pitch-masked HSV K-Means (k=2) for team assignment, and proximity-based possession metrics.
## Install
```bash
pip install -r requirements.txt
```
## Run
```bash
python main.py --source input.mp4 --output output.mp4 --csv stats.csv
```
## Next-Step Upgrades
1. **Homography to meters**: Map pitch keypoints to a 2D tactical plane for true speeds and distances.
2. **Optical flow camera compensation**: Subtract pan/tilt motion before computing player displacement.
3. **Ball interpolation**: Fill missed ball detections with pandas linear interpolation and smoothing.
