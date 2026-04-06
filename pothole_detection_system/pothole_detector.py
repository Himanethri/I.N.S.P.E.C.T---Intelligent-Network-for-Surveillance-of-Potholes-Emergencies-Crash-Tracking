from ultralytics import YOLO

class PotholeDetector:
    def __init__(self, model_path="yolov8n.pt"): # Use a segmentation or detection model
        self.model = YOLO(model_path)
    
    def detect(self, frame):
        # Run detection on the frame
        results = self.model(frame, verbose=False)
        boxes = results[0].boxes
        
        detected_potholes = []
        if boxes is not None:
            # Assuming 'pothole' is a specific class or we just take all detections if it's a dedicated model
            # For a generic model this might need class filtering. Assuming a dedicated model for potholes.
            # If using yolov8n.pt (COCO), pothole is not a class. For this assignment, we'll return all boxes 
            # if user hasn't provided a specific pothole model, but they should replace the model path.
            # Let's assume class 0 for pothole in their custom model.
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                detected_potholes.append(xyxy)
                
        return detected_potholes
