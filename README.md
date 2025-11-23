# Feature Detection and Matching

Implementation of Harris and FAST keypoint detectors with matching algorithms for panorama stitching.

## Features

**Exercise 1: Detection**
- Harris corner detector (rectangular/Gaussian windows, NMS)
- FAST detector (configurable threshold, NMS)

**Exercise 2: Matching**
- Block-based descriptors
- Cross-check and ratio test matching
- Distance metrics: L1, L2, Correlation

## Technologies

Python, OpenCV, NumPy, Matplotlib, SciPy

## Usage
```python
from src.detector import Harris

detector = Harris(K=0.04, window_type='Gaussienne')
score, keypoints, img = detector.Detect_corner(img, window_size=5, NMS_Activate=True)
descriptors, kp = detector.bloc_descriptor(img, keypoints, radius=8)
matches = detector.match(desc1, desc2, method='cross_check', metric='correlation')
```

## Author

Arezki - M2 Automatique Robotique, Sorbonne Université
