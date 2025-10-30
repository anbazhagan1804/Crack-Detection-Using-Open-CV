import cv2
import numpy as np
import os
import glob


# --- 1. Core Processing Function (Your Pipeline) ---

def process_image(frame, output_dir=None, base_filename="frame", show_gui=False):
    """
    Applies the custom 11-step image processing pipeline.
    """
    # Keep original for visualization
    original_for_viz = frame.copy()

    # --- Pipeline Stage 1: Grayscale ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Pipeline Stage 2: Gaussian Blur (Optional) ---
    # Good practice for noise reduction before Canny
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # --- Pipeline Stage 3: Log Transform ---
    # Rationale: Enhance low-intensity details (faint cracks)
    # We use np.log1p to calculate log(1 + x) to avoid errors with log(0)
    log_transformed = np.log1p(blurred.astype(np.float32))
    # Normalize back to 0-255 uint8 range for display and Canny
    cv2.normalize(log_transformed, log_transformed, 0, 255, cv2.NORM_MINMAX)
    log_img_uint8 = log_transformed.astype(np.uint8)

    # --- Pipeline Stage 4: Bilateral Filter (Optional) ---
    # Rationale: Denoise while keeping edges crisp
    # (d=9, sigmaColor=75, sigmaSpace=75) are common defaults
    bilateral_img = cv2.bilateralFilter(log_img_uint8, d=9, sigmaColor=75, sigmaSpace=75)

    # --- Pipeline Stage 5: Canny Edge Detection ---
    # Rationale: Extract thin edges.
    # TUNE THESE THRESHOLDS
    canny_edges = cv2.Canny(bilateral_img, 50, 150)

    # --- Pipeline Stage 6: Morphological Closing ---
    # Rationale: Connect fragmented edges
    # TUNE KERNEL SIZE
    kernel_size = (7, 7)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    closed_mask = cv2.morphologyEx(canny_edges, cv2.MORPH_CLOSE, kernel)

    # --- Pipeline Stage 7: ORB Keypoint Detection ---
    # Rationale: Quantify "interestingness" on the crack mask
    # We limit nfeatures to 500
    orb = cv2.ORB_create(nfeatures=500)
    keypoints = orb.detect(closed_mask, None)

    # --- Pipeline Stage 8 & 9: Count Keypoints & Decide ---
    kp_count = len(keypoints)

    # TUNE THIS THRESHOLD
    DAMAGE_THRESHOLD = 10

    if kp_count > DAMAGE_THRESHOLD:
        result_text = f"Damage Found ({kp_count} keypoints)"
        result_color = (0, 0, 255)  # Red
    else:
        result_text = f"No Damage Found ({kp_count} keypoints)"
        result_color = (0, 255, 0)  # Green

    # --- Pipeline Stage 8: Visualize Keypoints ---
    # Draw keypoints on the original image
    final_visualization = cv2.drawKeypoints(original_for_viz, keypoints, None, color=(0, 255, 0), flags=0)
    # Add the result text
    cv2.putText(final_visualization, result_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, result_color, 2, cv2.LINE_AA)

    # Visualization for the closed mask
    closed_mask_bgr = cv2.cvtColor(closed_mask, cv2.COLOR_GRAY2BGR)
    closed_viz = cv2.drawKeypoints(closed_mask_bgr, keypoints, None, color=(0, 255, 0), flags=0)

    # --- Pipeline Stage 10: Save Stage Images ---
    if output_dir:  # Only save if an output_dir is provided
        try:
            cv2.imwrite(os.path.join(output_dir, f"{base_filename}_01_gray.jpg"), gray)
            cv2.imwrite(os.path.join(output_dir, f"{base_filename}_02_log_transform.jpg"), log_img_uint8)
            cv2.imwrite(os.path.join(output_dir, f"{base_filename}_03_bilateral.jpg"), bilateral_img)
            cv2.imwrite(os.path.join(output_dir, f"{base_filename}_04_canny.jpg"), canny_edges)
            cv2.imwrite(os.path.join(output_dir, f"{base_filename}_05_closed_mask.jpg"), closed_mask)
            cv2.imwrite(os.path.join(output_dir, f"{base_filename}_06_final_result.jpg"), final_visualization)
            cv2.imwrite(os.path.join(output_dir, f"{base_filename}_07_closed_keypoints.jpg"), closed_viz)
        except Exception as e:
            print(f"Error saving images for {base_filename}: {e}")

    # --- Pipeline Stage 11: Display GUI Windows (Optional) ---
    if show_gui:
        cv2.imshow('Final Result (Your Pipeline)', final_visualization)
        # Show debug windows
        cv2.imshow('Debug: Canny Edges', canny_edges)
        cv2.imshow('Debug: Closed Mask', closed_mask)
        cv2.imshow('Debug: Keypoints on Mask', closed_viz)

    # Return the key keydown for the main loop
    return cv2.waitKey(1) if show_gui else 0


# --- 2. Mode-Specific Functions ---

def run_realtime_mode():
    """Starts the webcam and processes the feed in real-time."""
    print("Starting real-time mode... Press 'q' to quit.")
    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("Error: Could not open video capture device.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Can't receive frame. Exiting ...")
            break

        # Process the current frame
        # We don't save images in real-time (output_dir=None)
        key = process_image(frame, output_dir=None, base_filename="live", show_gui=True)

        # Exit on 'q'
        if key == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Real-time mode stopped.")


def run_folder_mode():
    """Asks for a folder path and processes all images inside it."""
    folder_path = input("Enter the path to your image folder: ")

    if not os.path.isdir(folder_path):
        print(f"Error: Folder not found at '{folder_path}'")
        return

    # Find all supported images
    image_extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff')
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))

    if not image_files:
        print(f"No images found in '{folder_path}'")
        return

    print(f"Found {len(image_files)} images. Processing...")
    print("Press 'q' to quit, or any other key to advance to the next image.")

    # Create an output sub-directory for the pipeline stages
    output_dir = os.path.join(folder_path, "pipeline_output")
    os.makedirs(output_dir, exist_ok=True)
    print(f"All stage images will be saved in: '{output_dir}'")

    for image_path in image_files:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Warning: Could not read image {image_path}. Skipping.")
            continue

        print(f"Processing: {image_path}")

        # Get a base name for saving files
        base_filename = os.path.splitext(os.path.basename(image_path))[0]

        # Process the image, save outputs, and show GUI
        # We use waitKey(0) to pause on each image
        process_image(frame, output_dir, base_filename, show_gui=True)

        key = cv2.waitKey(0)  # Waits indefinitely for a key
        if key == ord('q'):
            break

    # Cleanup
    cv2.destroyAllWindows()
    print("Folder processing complete.")


# --- 3. Main Menu ---
def main():
    print("--- Custom Pipeline Damage Detector ---")
    print("Select an operation mode:")
    print("  1: Real-time (from built-in camera)")
    print("  2: Folder (batch process images)")
    print("---------------------------------------")

    choice = input("Enter your choice (1 or 2): ")

    if choice == '1':
        run_realtime_mode()
    elif choice == '2':
        run_folder_mode()
    else:
        print("Invalid choice. Please run the script again and enter 1 or 2.")


# --- Run the script ---
if __name__ == "__main__":
    main()