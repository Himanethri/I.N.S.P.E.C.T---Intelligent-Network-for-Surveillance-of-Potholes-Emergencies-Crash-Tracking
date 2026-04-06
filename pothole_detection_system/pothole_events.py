import cv2
import os
import time

def process_pothole_event(frame, boxes, output_dir):
    timestamp = int(time.time())
    screenshot_path = os.path.join(output_dir, f"pothole_{timestamp}.jpg")
    
    # Draw bounding boxes
    annotated_frame = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(annotated_frame, "Pothole", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
    # Save the screenshot
    cv2.imwrite(screenshot_path, annotated_frame)
    return screenshot_path
