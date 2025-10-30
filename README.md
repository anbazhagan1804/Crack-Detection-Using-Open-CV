# Custom Pipeline Damage Detector

A computer vision application that detects surface damage (such as cracks) using an 11-stage image processing pipeline. The system can process images in real-time from a webcam or batch process images from a folder.

## Features

- **Real-time Detection**: Process live video feed from webcam
- **Batch Processing**: Process multiple images from a folder
- **11-Stage Pipeline**: Comprehensive image processing workflow
- **Visual Debugging**: View intermediate processing stages
- **Automatic Saving**: Save all pipeline stages for analysis

## Requirements

```
opencv-python (cv2)
numpy
```

Install dependencies:
```bash
pip install opencv-python numpy
```

## Pipeline Stages

The damage detection pipeline consists of 11 stages:

1. **Grayscale Conversion**: Convert color image to grayscale
2. **Gaussian Blur**: Reduce noise (kernel size: 5x5)
3. **Log Transform**: Enhance low-intensity details using logarithmic transformation
4. **Bilateral Filter**: Denoise while preserving edges (d=9, sigmaColor=75, sigmaSpace=75)
5. **Canny Edge Detection**: Extract thin edges (thresholds: 50, 150)
6. **Morphological Closing**: Connect fragmented edges (kernel: 7x7)
7. **ORB Keypoint Detection**: Detect feature points on crack mask (max 500 features)
8. **Keypoint Visualization**: Draw detected keypoints on original image
9. **Damage Decision**: Classify as damaged if keypoints > threshold (default: 10)
10. **Stage Image Saving**: Save all intermediate processing stages
11. **GUI Display**: Show results and debug windows

## Usage

### Run the Application

```bash
python damage_detector.py
```

### Mode Selection

When you run the script, you'll be prompted to choose a mode:

#### Mode 1: Real-time Detection
- Uses your webcam (device index 1 by default)
- Displays live processing results
- Press 'q' to quit

#### Mode 2: Folder Processing
- Enter the path to a folder containing images
- Processes all images (.jpg, .jpeg, .png, .bmp, .tiff)
- Creates a `pipeline_output` subfolder with all stage images
- Press any key to advance to next image
- Press 'q' to quit early

## Configuration & Tuning

You can adjust these parameters in the `process_image()` function:

### Canny Edge Detection
```python
canny_edges = cv2.Canny(bilateral_img, 50, 150)
```
- Lower first threshold: More sensitive to edges
- Higher second threshold: More selective edges

### Morphological Closing
```python
kernel_size = (7, 7)
```
- Larger kernel: Connect more distant edges
- Smaller kernel: Preserve finer details

### Damage Threshold
```python
DAMAGE_THRESHOLD = 10
```
- Lower threshold: More sensitive to damage
- Higher threshold: Only detect severe damage

### Webcam Device
```python
cap = cv2.VideoCapture(1)
```
- Change `1` to `0` for default camera
- Try `2`, `3`, etc. for other cameras

## Output Files

When processing folders, the following images are saved for each input image:

- `[filename]_01_gray.jpg` - Grayscale conversion
- `[filename]_02_log_transform.jpg` - Log transformed image
- `[filename]_03_bilateral.jpg` - Bilateral filtered image
- `[filename]_04_canny.jpg` - Canny edge detection
- `[filename]_05_closed_mask.jpg` - Morphologically closed mask
- `[filename]_06_final_result.jpg` - Final result with keypoints and verdict
- `[filename]_07_closed_keypoints.jpg` - Keypoints on closed mask

## Example Workflow

1. Run the script: `python damage_detector.py`
2. Select mode: Enter `2` for folder processing
3. Enter folder path: `/path/to/your/images`
4. Review results in GUI windows
5. Check `pipeline_output` folder for saved stages

## Troubleshooting

**Camera not opening?**
- Change the camera index from `1` to `0` in `run_realtime_mode()`
- Ensure no other application is using the camera

**No images found?**
- Verify the folder path is correct
- Check that images have supported extensions (.jpg, .jpeg, .png, .bmp, .tiff)

**Too many/few detections?**
- Adjust `DAMAGE_THRESHOLD` (lower = more sensitive)
- Tune Canny thresholds for edge detection
- Modify morphological kernel size

## Algorithm Overview

The damage detection works by:
1. Enhancing low-intensity features (cracks) with log transform
2. Detecting edges using Canny algorithm
3. Connecting fragmented edges with morphological closing
4. Identifying feature-rich areas using ORB keypoint detection
5. Classifying based on keypoint density

## License

Free to use and modify for your projects.

## Contributing

Feel free to adjust pipeline parameters and thresholds for your specific use case.
