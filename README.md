# DepthMapper 📷🔍

DepthMapper is a Python-based software implementation of a depth sensor (similar to a Time of Flight sensor or structured light camera). Using a standard 2D webcam and the **MiDaS** monocular depth estimation model, it generates a real-time depth heatmap, estimates relative distance in the center of the frame, and exports point cloud data for further analysis.

This project serves as a foundational bridge into LiDAR data structures and point cloud processing.

## Features

* **Live Depth Heatmap:** Generates real-time depth visualizations from a standard webcam feed.
* **Center Distance Estimation:** Calculates and displays the relative inverse depth of objects in the center crosshair in real-time.
* **Colormap Tuning:** Utilizes the `MAGMA` colormap to distinctly highlight foreground (bright) vs. background (dark) objects.
* **Point Cloud Export:** Saves a single frame of depth data into a CSV file with `x`, `y`, and `depth` dimensions.
* **Depth Distribution Visualization:** Generates a matplotlib histogram showing the frequency of depth values in a captured frame.

## Tech Stack

* **Python 3.x**
* **OpenCV:** Video capture, frame preprocessing, UI drawing, and colormapping.
* **PyTorch:** Loading and executing the `MiDaS_small` model via Torch Hub.
* **NumPy:** Matrix operations, center region calculations, and CSV data structuring.
* **Matplotlib:** Plotting the depth distribution histogram.

## Installation

1. Clone this repository.
2. Install the required dependencies:
   ```bash
   pip install torch torchvision opencv-python numpy matplotlib