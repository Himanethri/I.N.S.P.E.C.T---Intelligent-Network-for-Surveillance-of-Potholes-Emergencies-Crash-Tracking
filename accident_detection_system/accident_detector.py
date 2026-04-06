from ultralytics import YOLO
import numpy as np
from collections import deque
import cv2
from .cnn_model import AccidentCNNModel

# Expanded vehicle classes for more robust tracking
# bicycle=1, car=2, motorcycle=3, bus=5, train=6, truck=7
VEHICLE_CLASSES = [1, 2, 3, 5, 6, 7]

class AccidentDetector:
    def __init__(self, 
                 model_path="yolov8n.pt",
                 speed_threshold=1.5,      # Lowered from 3.0: Catch slower motion
                 slowdown_ratio=0.50,      
                 iou_threshold=0.05,       # Lowered from 0.10: Catch side-swipes or minor overlaps
                 history_len=12,           
                 confirm_frames=1,         # Lowered from 2: Immediate trigger for sampled frames
                 cooldown_frames=20,
                 cnn_json=None,
                 cnn_weights=None):
        
        self.model = YOLO(model_path)
        
        # --- [NEW] CNN Verification Module ---
        self.cnn_verifier = None
        if cnn_json and cnn_weights:
            self.cnn_verifier = AccidentCNNModel(cnn_json, cnn_weights)
        # --------------------------------------
        self.prev_positions = {}
        self.speed_history = {}
        self.cooldown = {}
        self.confirm_counter = 0
        self.frame_count = 0
        
        # Tunable parameters
        self.speed_threshold = speed_threshold
        self.slowdown_ratio = slowdown_ratio
        self.iou_threshold = iou_threshold
        self.history_len = history_len
        self.confirm_frames = confirm_frames
        self.cooldown_frames = cooldown_frames

    def iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1, y1, x2, y2 = box1
        x1b, y1b, x2b, y2b = box2

        xi1 = max(x1, x1b)
        yi1 = max(y1, y1b)
        xi2 = min(x2, x2b)
        yi2 = min(y2, y2b)

        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        union = ((x2 - x1) * (y2 - y1)) + ((x2b - x1b) * (y2b - y1b)) - inter
        return inter / union if union > 0 else 0.0

    def center(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def detect(self, frame):
        self.frame_count += 1
        accident_flag = False
        final_boxes = []

        # Run tracking (Lowered conf to 0.20 for better detection in messy clips)
        results = self.model.track(frame, conf=0.20, iou=0.45, persist=True, verbose=False)
        boxes = results[0].boxes

        if boxes is None or boxes.id is None:
            # No detections -> reset confirmation but keep cooldown decaying
            self.confirm_counter = max(0, self.confirm_counter - 1)
            self._decay_cooldown()
            return False, []

        ids = boxes.id.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)

        # Filter vehicles only
        mask = np.isin(cls, VEHICLE_CLASSES)
        ids = ids[mask]
        xyxy = xyxy[mask]
        final_boxes = xyxy.copy()

        if len(ids) == 0:
            self.confirm_counter = max(0, self.confirm_counter - 1)
            self._decay_cooldown()
            return False, final_boxes

        # ============== SPEED TRACKING ==============
        current_positions = {}
        for i, box in enumerate(xyxy):
            obj_id = ids[i]
            center = self.center(box)
            current_positions[obj_id] = center

            if obj_id in self.prev_positions:
                # Speed in pixels (Euclidean distance between centers)
                dx = center[0] - self.prev_positions[obj_id][0]
                dy = center[1] - self.prev_positions[obj_id][1]
                sp = np.hypot(dx, dy)  # more stable than linalg.norm on tuples

                if obj_id not in self.speed_history:
                    self.speed_history[obj_id] = deque(maxlen=self.history_len)

                self.speed_history[obj_id].append(sp)

            self.prev_positions[obj_id] = center

        # Cleanup old tracks that haven't appeared recently
        self._cleanup_old_tracks(current_positions.keys())

        # ============== COLLISION / ACCIDENT DETECTION ==============
        n = len(xyxy)
        for i in range(n):
            for j in range(i + 1, n):
                box1, box2 = xyxy[i], xyxy[j]
                id1, id2 = ids[i], ids[j]

                pair = tuple(sorted((id1, id2)))

                if self.iou(box1, box2) > self.iou_threshold:
                    # Potential collision zone
                    if (id1 in self.speed_history and 
                        id2 in self.speed_history and 
                        len(self.speed_history[id1]) >= 2 and 
                        len(self.speed_history[id2]) >= 2):

                        h1 = list(self.speed_history[id1])
                        h2 = list(self.speed_history[id2])

                        # Recent average speed 
                        s1_prev = np.mean(h1[:-1])
                        s2_prev = np.mean(h2[:-1])

                        s1_now = h1[-1]
                        s2_now = h2[-1]

                        # Sudden slowdown + was moving reasonably fast
                        if (s1_prev > self.speed_threshold and s2_prev > self.speed_threshold):
                            if (s1_now < s1_prev * self.slowdown_ratio or 
                                s2_now < s2_prev * self.slowdown_ratio):

                                if pair not in self.cooldown or self.cooldown[pair] <= 0:
                                    # --- [STRICTER CHECK] Stage 1 (YOLO) Triggered ---
                                    # Log for debugging
                                    print(f"⚠️ [YOLO] Potential Accident between {id1} and {id2} (IoU={self.iou(box1, box2):.2f})")
                                    print(f"   Speed drop: {id1}: {s1_prev:.1f}->{s1_now:.1f}, {id2}: {s2_prev:.1f}->{s2_now:.1f}")

                                    is_visually_accident = True
                                    if self.cnn_verifier and self.cnn_verifier.model is not None:
                                        # Pass the frame to CNN for confirmation
                                        is_visually_accident, confidence = self.cnn_verifier.predict(frame)
                                        if is_visually_accident:
                                            print(f"📊 [CNN] Accident Visual CONFIRMED (Conf: {confidence:.2f})")
                                        else:
                                            print(f"📉 [CNN] Accident Rejected visually (Conf: {confidence:.2f})")
                                    else:
                                        if self.cnn_verifier:
                                            # Case where files are missing
                                            pass 

                                    if is_visually_accident:
                                        accident_flag = True
                                        self.cooldown[pair] = self.cooldown_frames
                                else:
                                    self.cooldown[pair] -= 1

        # ============== MULTI-FRAME CONFIRMATION ==============
        if accident_flag:
            self.confirm_counter += 1
        else:
            self.confirm_counter = max(0, self.confirm_counter - 1)

        detected = self.confirm_counter >= self.confirm_frames

        # Decay cooldowns
        self._decay_cooldown()

        return detected, final_boxes

    def _decay_cooldown(self):
        to_remove = []
        for pair in self.cooldown:
            self.cooldown[pair] -= 1
            if self.cooldown[pair] <= 0:
                to_remove.append(pair)
        for p in to_remove:
            del self.cooldown[p]

    def _cleanup_old_tracks(self, active_ids):
        """Remove tracks not seen in last ~30 frames"""
        current_set = set(active_ids)
        to_remove = [oid for oid in self.prev_positions if oid not in current_set]
        for oid in to_remove:
            self.prev_positions.pop(oid, None)
            self.speed_history.pop(oid, None)
