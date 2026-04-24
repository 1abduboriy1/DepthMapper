import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import csv
import time

def export_point_cloud_csv(depth_map, filename="point_cloud.csv"):
    """Exports a single depth frame to a CSV with x, y, depth columns."""
    print(f"Exporting point cloud to {filename}...")
    h, w = depth_map.shape
    
    # Create coordinate grids
    x_coords, y_coords = np.meshgrid(np.arange(w), np.arange(h))
    
    # Flatten the arrays
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    depth_flat = depth_map.flatten()
    
    # Stack into columns and save
    data = np.column_stack((x_flat, y_flat, depth_flat))
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'y', 'depth'])
        writer.writerows(data)
    print("Export complete!")

def plot_depth_histogram(depth_map):
    """Visualizes the depth distribution of a single frame as a histogram."""
    print("Generating depth distribution histogram...")
    plt.figure(figsize=(8, 5))
    plt.hist(depth_map.flatten(), bins=100, color='purple', alpha=0.75)
    plt.title('Depth Distribution Histogram')
    plt.xlabel('Relative Depth (MiDaS output)')
    plt.ylabel('Pixel Count')
    plt.grid(axis='y', alpha=0.75)
    plt.savefig('depth_histogram.png')
    plt.show()

def main():
    print("Loading MiDaS-small model... (This may take a moment on first run)")
    model_type = "MiDaS_small"
    
    # Load model and transforms from Torch Hub
    midas = torch.hub.load("intel-isl/MiDaS", model_type)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    midas.to(device)
    midas.eval()
    
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform
    print(f"Model loaded and running on: {device}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("\n--- Controls ---")
    print("Press 's' to save a frame (CSV + Histogram)")
    print("Press 'q' to quit")
    print("----------------\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to RGB for MiDaS
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = transform(img).to(device)

        # Predict Depth
        with torch.no_grad():
            prediction = midas(input_batch)
            
            # Resize the prediction to match the original image resolution
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        # Move to CPU and convert to numpy
        depth_map = prediction.cpu().numpy()

        # Normalize depth map to 0-255 for colorization
        depth_map_normalized = cv2.normalize(
            depth_map, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )

        # Tune the Colormap (MAGMA provides a great thermal/LiDAR look)
        depth_colormap = cv2.applyColorMap(depth_map_normalized, cv2.COLORMAP_MAGMA)

        # Center Region Distance Estimation
        h, w = depth_map.shape
        center_x, center_y = w // 2, h // 2
        box_size = 40  # 40x40 pixel center box
        
        # Extract the center region and calculate mean relative depth
        center_region = depth_map[
            center_y - box_size//2 : center_y + box_size//2, 
            center_x - box_size//2 : center_x + box_size//2
        ]
        mean_relative_depth = np.mean(center_region)

        # Draw UI: Center Box and Depth Text
        cv2.rectangle(
            depth_colormap, 
            (center_x - box_size//2, center_y - box_size//2), 
            (center_x + box_size//2, center_y + box_size//2), 
            (0, 255, 0), 2
        )
        
        # Note: MiDaS outputs *inverse* depth (larger number = closer)
        cv2.putText(
            depth_colormap, 
            f"Rel Inverse Depth: {mean_relative_depth:.1f}", 
            (20, 40), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (0, 255, 0), 
            2, 
            cv2.LINE_AA
        )

        # Display the live feed
        cv2.imshow('DepthMapper Live Feed', depth_colormap)

        # Handle keypresses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            export_point_cloud_csv(depth_map)
            plot_depth_histogram(depth_map)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()