import time

class TemporalValidator:
    def __init__(self, required_confirmations=3):
        self.history = []
        self.required_confirmations = required_confirmations
        self.current_consecutive = 0
        
    def update_and_validate(self, detections):
        """
        Simple validation: If there are ANY potholes detected in consecutive samples, increment counter.
        If counter >= required_confirmations, it's confirmed.
        """
        if len(detections) > 0:
            self.current_consecutive += 1
        else:
            self.current_consecutive = 0
            
        if self.current_consecutive >= self.required_confirmations:
            return True
        return False
