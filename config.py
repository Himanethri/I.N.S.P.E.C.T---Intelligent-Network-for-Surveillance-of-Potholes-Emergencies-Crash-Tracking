import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(BASE_DIR, "videos")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
POTHOLE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "potholes")
POTHOLE_DETECTED_DIR = os.path.join(POTHOLE_OUTPUT_DIR, "detected")
POTHOLE_CONFIRMED_DIR = os.path.join(POTHOLE_OUTPUT_DIR, "confirmed")
ACCIDENT_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "accidents")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Ensure required directories exist
for directory in [VIDEO_DIR, POTHOLE_OUTPUT_DIR, POTHOLE_DETECTED_DIR, POTHOLE_CONFIRMED_DIR, ACCIDENT_OUTPUT_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# =====================================================================
# ⚙️ EASY CONFIGURATION ZONE
# Change these filenames to use completely different videos or models!
# =====================================================================

# 1. Video file to process (Place this video inside the 'videos' folder)
VIDEO_FILENAME = "kaggle_test.mp4" 

# 2. Model for Pothole Detection (Place this model inside the 'models' folder)
# This will be your currently existing best.pt model
POTHOLE_MODEL_FILENAME = "best.pt"  

# 3. Model for Accident Detection (Place this model inside the 'models' folder)
# Default is yolov8n.pt, but you can change it to another model if you have one
ACCIDENT_MODEL_FILENAME = "yolov8n.pt" 

# --- FOR HYBRID UPGRADE (CNN) ---
ACCIDENT_CNN_JSON_FILENAME = "accident_model.json"
ACCIDENT_CNN_WEIGHTS_FILENAME = "accident_model_weights.h5" 
# -------------------------------

# =====================================================================
# 📧 EMAIL ALERT CONFIGURATION
# You MUST enter your credentials here to actually receive the emails!
# If using Gmail, you need an "App Password" (your regular password won't work).
# =====================================================================
SENDER_EMAIL = "probablynotaspam@gmail.com"
SENDER_APP_PASSWORD = "nwytqdyxnsquvhsg"
RECEIVER_EMAIL = "yoogong826@gmail.com"
ENABLE_EMAIL_ALERTS = True  # Set to True when you've filled in the above

# Advanced Configuration for independent modules
POTHOLE_SAMPLING_INTERVAL_SECONDS = 5.0
ACCIDENT_SAMPLING_INTERVAL_SECONDS = 0.25  # 0.25 seconds instead of raw frames

# Automatically Computed Paths based on your filenames above
DEFAULT_VIDEO_PATH = os.path.join(VIDEO_DIR, VIDEO_FILENAME)
POTHOLE_MODEL_PATH = os.path.join(MODELS_DIR, POTHOLE_MODEL_FILENAME)
ACCIDENT_MODEL_PATH = os.path.join(MODELS_DIR, ACCIDENT_MODEL_FILENAME)

# Hybrid CNN Upgrade paths (Disabled until you have model_weights.h5)
ACCIDENT_CNN_JSON_PATH = None # os.path.join(MODELS_DIR, ACCIDENT_CNN_JSON_FILENAME)
ACCIDENT_CNN_WEIGHTS_PATH = None # os.path.join(MODELS_DIR, ACCIDENT_CNN_WEIGHTS_FILENAME)
