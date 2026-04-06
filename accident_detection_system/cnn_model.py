try:
    from keras.models import Sequential
    from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, BatchNormalization, Input
except ImportError:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, BatchNormalization, Input

import numpy as np
import cv2
import os

class AccidentCNNModel:
    """
    Inference wrapper for the CNN-based accident classification model.
    Inspired by krishrustagi/Accident-Detection-System.
    """
    class_labels = ['Accident', "No Accident"]

    def __init__(self, json_path, weights_path):
        self.json_path = json_path
        self.weights_path = weights_path
        self.model = None
        
        if not os.path.exists(json_path) or not os.path.exists(weights_path):
            print(f"⚠️ [CNN] WARNING: Model files not found at {json_path} or {weights_path}")
            print("CNN verification will be skipped.")
            return

        try:
            # We skip reading the JSON and manually build the model to avoid
            # Keras 2 -> Keras 3 compatibility issues with model_from_json.
            # The architecture below matches exactly what was in the model.json file.
            
            self.model = Sequential([
                Input(shape=(250, 250, 3)),
                BatchNormalization(),
                Conv2D(32, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                Conv2D(64, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                Conv2D(128, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                Conv2D(256, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                Flatten(),
                Dense(512, activation='relu'),
                Dense(2, activation='softmax')
            ])
            
            self.model.load_weights(weights_path)
            print("✅ [CNN] Accident Verification Model (Rebuilt for Keras 3) loaded successfully.")
        except Exception as e:
            print(f"❌ [CNN] FATAL ERROR LOADING MODEL: {str(e)}")
            import traceback
            traceback.print_exc()
            self.model = None

    def predict(self, frame):
        """
        Returns (is_accident, confidence)
        """
        if self.model is None:
            return False, 0.0

        try:
            # Resize to 250x250 as required by the model architecture
            img = cv2.resize(frame, (250, 250))
            img = img.astype('float32') / 255.0  # Normalize if needed (standard for CNNs)
            img = np.expand_dims(img, axis=0)
            
            preds = self.model.predict(img, verbose=0)
            result_idx = np.argmax(preds[0])
            label = self.class_labels[result_idx]
            confidence = preds[0][result_idx]
            
            return (label == 'Accident'), confidence
        except Exception as e:
            print(f"⚠️ [CNN] Prediction error: {str(e)}")
            return False, 0.0
