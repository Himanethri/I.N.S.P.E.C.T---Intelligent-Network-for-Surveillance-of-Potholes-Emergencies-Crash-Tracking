import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque

model = YOLO('models/yolov8n.pt')
video_path = 'videos/dummy.mp4'
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

# Jump to 8 seconds to get history
cap.set(cv2.CAP_PROP_POS_FRAMES, int(8 * fps))

prev_pos = {}
history = {}
VEHICLE_CLASSES = [1, 2, 3, 5, 6, 7]

def iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1b, y1b, x2b, y2b = box2
    xi1, yi1, xi2, yi2 = max(x1, x1b), max(y1, y1b), min(x2, x2b), min(y2, y2b)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = ((x2 - x1) * (y2 - y1)) + ((x2b - x1b) * (y2b - y1b)) - inter
    return inter / union if union > 0 else 0

print("Scanning Frame 240-330 (8.0s - 11.0s)...")

for fno in range(240, 331):
    ret, frame = cap.read()
    if not ret: break
    
    results = model.track(frame, persist=True, conf=0.15, verbose=False)
    boxes = results[0].boxes
    if boxes is None or boxes.id is None: continue
    
    ids = boxes.id.cpu().numpy().astype(int)
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    
    current_pos = {}
    for i, obj_id in enumerate(ids):
        if cls[i] not in VEHICLE_CLASSES: continue
        
        box = xyxy[i]
        center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
        current_pos[obj_id] = (center, box)
        
        if obj_id in prev_pos:
            d = np.hypot(center[0]-prev_pos[obj_id][0][0], center[1]-prev_pos[obj_id][0][1])
            if obj_id not in history: history[obj_id] = []
            history[obj_id].append(d)
    
    # Check all pairs for IoU
    active_ids = list(current_pos.keys())
    for i in range(len(active_ids)):
        for j in range(i+1, len(active_ids)):
            id1, id2 = active_ids[i], active_ids[j]
            overlap = iou(current_pos[id1][1], current_pos[id2][1])
            if overlap > 0.01:
                s1 = history[id1][-1] if id1 in history and history[id1] else 0
                s2 = history[id2][-1] if id2 in history and history[id2] else 0
                print(f"Frame {fno}: IDs {id1}&{id2} | IoU: {overlap:.4f} | Speeds: {id1}:{s1:.1f}, {id2}:{s2:.1f}")

    prev_pos = current_pos

cap.release()
