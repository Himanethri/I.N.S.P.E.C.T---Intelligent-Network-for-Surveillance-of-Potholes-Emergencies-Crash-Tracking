import cv2
import time
import os

from config import (
    DEFAULT_VIDEO_PATH,
    POTHOLE_MODEL_PATH,
    ACCIDENT_MODEL_PATH,
    POTHOLE_SAMPLING_INTERVAL_SECONDS,
    ACCIDENT_SAMPLING_INTERVAL_SECONDS,
    POTHOLE_DETECTED_DIR,
    POTHOLE_CONFIRMED_DIR,
    ACCIDENT_OUTPUT_DIR,
    ACCIDENT_CNN_JSON_PATH,
    ACCIDENT_CNN_WEIGHTS_PATH
)

# Import Pothole Module
from pothole_detection_system.pothole_detector import PotholeDetector
from pothole_detection_system.temporal_validation import TemporalValidator
from pothole_detection_system.pothole_events import process_pothole_event
from pothole_detection_system.alerts import trigger_alert as alert_pothole

# Import Accident Module
from accident_detection_system.accident_detector import AccidentDetector
from accident_detection_system.accident_events import process_accident_event
from accident_detection_system.alerts import trigger_alert as alert_accident

# Import Preprocessing
from preprocessing import preprocess

def main():
    if not os.path.exists(DEFAULT_VIDEO_PATH):
        print(f"Error: Video file not found at {DEFAULT_VIDEO_PATH}")
        print("Please place a video file or update config.py")
        return

    # Initialize Modules
    print("Initializing Models...")
    pothole_detector = PotholeDetector(model_path=POTHOLE_MODEL_PATH) 
    pothole_validator = TemporalValidator(required_confirmations=3)
    
    accident_detector = AccidentDetector(
        model_path=ACCIDENT_MODEL_PATH,
        cnn_json=ACCIDENT_CNN_JSON_PATH,
        cnn_weights=ACCIDENT_CNN_WEIGHTS_PATH
    )

    cap = cv2.VideoCapture(DEFAULT_VIDEO_PATH)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    # Calculate intervals based on time and FPS
    pothole_frame_interval = int(fps * POTHOLE_SAMPLING_INTERVAL_SECONDS)
    accident_frame_interval = max(1, int(fps * ACCIDENT_SAMPLING_INTERVAL_SECONDS))

    print(f"Video FPS: {fps:.2f}")
    print(f"Pothole Detection Interval: Every {pothole_frame_interval} frames (approx {POTHOLE_SAMPLING_INTERVAL_SECONDS}s)")
    print(f"Accident Detection Interval: Every {accident_frame_interval} frames (approx {ACCIDENT_SAMPLING_INTERVAL_SECONDS}s)")

    frame_count = 0
    start_time = time.time()

    print("Starting Processing Pipeline...")

    reference_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Capture very first frame as reference for ECC alignment
        if reference_frame is None:
            reference_frame = frame.copy()

        frame_count += 1
        
        # ⏳ Progress indicator so you know it's not frozen
        if frame_count % 100 == 0:
            print(f"... Processed {frame_count} frames ...")
            
        # ---------------------------------------------------------
        # 1. POTHOLE DETECTION PATH (Independent)
        # ---------------------------------------------------------
        if frame_count % pothole_frame_interval == 0:
            # Apply Preprocessing Pipeline before detection
            pothole_frame = preprocess(frame.copy(), reference=reference_frame)
            
            # Detect on enhanced frame
            pothole_boxes = pothole_detector.detect(pothole_frame)
            
            # 1. Save all raw detections
            if len(pothole_boxes) > 0:
                p_path = process_pothole_event(frame, pothole_boxes, POTHOLE_DETECTED_DIR)
                print(f"-> [Pothole Detected] Screenshot saved: {p_path}")

            # Validate for confirmation (3 consecutive required)
            is_confirmed = pothole_validator.update_and_validate(pothole_boxes)
            
            if is_confirmed:
                screenshot_path = process_pothole_event(frame, pothole_boxes, POTHOLE_CONFIRMED_DIR)
                alert_pothole(screenshot_path=screenshot_path)
                print(f"-> [Pothole Confirmed] Screenshot saved: {screenshot_path}")

        # ---------------------------------------------------------
        # 2. ACCIDENT DETECTION PATH (Independent)
        # ---------------------------------------------------------
        if frame_count % accident_frame_interval == 0:
            # Apply same Preprocessing Pipeline for accident logic
            acc_frame = preprocess(frame.copy(), reference=reference_frame)
            
            accident_detected, accident_boxes = accident_detector.detect(acc_frame)
            
            if accident_detected:
                screenshot_path = process_accident_event(frame, accident_boxes, ACCIDENT_OUTPUT_DIR)
                alert_accident(screenshot_path=screenshot_path)
                print(f"-> [Accident] Screenshot saved: {screenshot_path}")

    cap.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"Processing Complete! Processed {frame_count} frames in {elapsed:.1f}s")

if __name__ == "__main__":
    main()
