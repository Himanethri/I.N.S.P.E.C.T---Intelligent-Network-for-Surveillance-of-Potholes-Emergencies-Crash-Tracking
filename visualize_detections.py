import cv2
import os
from ultralytics import YOLO

# Load model
model = YOLO('models/yolov8n.pt')

# Open video
video_path = 'videos/dummy.mp4'
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

# Output dir
output_dir = 'debug_frames'
os.makedirs(output_dir, exist_ok=True)

# Jump to 9 seconds
start_frame = int(9 * fps)
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

print(f"Sampling 10 frames starting from frame {start_frame} (9.0s)...")

for i in range(10):
    ret, frame = cap.read()
    if not ret: break
    
    # Run detection
    results = model(frame, conf=0.2) # Lower conf for debugging
    
    # Draw boxes
    for result in results:
        annotated_frame = result.plot()
        
        # Save
        fname = os.path.join(output_dir, f"frame_{start_frame + i}.jpg")
        cv2.imwrite(fname, annotated_frame)
        print(f"Saved {fname} - Found {len(result.boxes)} detections")

cap.release()
