import os
import sys
import cv2
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import ACCIDENT_CNN_JSON_PATH, ACCIDENT_CNN_WEIGHTS_PATH, ACCIDENT_MODEL_PATH
from accident_detection_system.cnn_model import AccidentCNNModel
from accident_detection_system.accident_detector import AccidentDetector

def test_cnn():
    print("--- Testing CNN Model ---")
    print(f"Looking for JSON: {ACCIDENT_CNN_JSON_PATH}")
    print(f"Looking for Weights: {ACCIDENT_CNN_WEIGHTS_PATH}")
    
    import traceback
    try:
        cnn = AccidentCNNModel(ACCIDENT_CNN_JSON_PATH, ACCIDENT_CNN_WEIGHTS_PATH)
        if cnn.model is None:
            print("ERROR: CNN model instance exists but model property is None.")
        else:
            # Create a dummy image
            dummy_img = np.zeros((250, 250, 3), dtype=np.uint8)
            is_acc, conf = cnn.predict(dummy_img)
            print(f"Prediction on blank image: Result={is_acc}, Conf={conf:.4f}")
            print("CNN Test Passed!")
    except Exception:
        traceback.print_exc()


def test_yolo():
    print("\n--- Testing YOLO Model ---")
    detector = AccidentDetector(model_path=ACCIDENT_MODEL_PATH)
    print("YOLO Detector initialized.")
    
    # Create a dummy image
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    detected, boxes = detector.detect(dummy_img)
    print(f"Detection on blank image: {detected}, Boxes found: {len(boxes)}")
    print("YOLO Test Passed!")

if __name__ == "__main__":
    test_cnn()
    test_yolo()
