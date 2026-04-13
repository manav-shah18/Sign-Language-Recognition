"""
Utility functions for Sign Language Recognition System
- Feature extraction and normalization
- Prediction smoothing
- UI rendering helpers
"""

import numpy as np
import cv2
from collections import deque
from typing import List, Tuple, Optional, Dict


class PredictionSmoother:
    """
    Smooths predictions across frames to avoid flickering.
    Uses majority voting over a sliding window of frames.
    """
    
    def __init__(self, window_size: int = 5):
        """
        Args:
            window_size: Number of frames to consider for majority voting
        """
        self.window_size = window_size
        self.prediction_history = deque(maxlen=window_size)
        self.confidence_history = deque(maxlen=window_size)
    
    def add_prediction(self, prediction: int, confidence: float) -> Tuple[Optional[int], float, bool]:
        """
        Add a prediction and return smoothed prediction.
        
        Args:
            prediction: Class label
            confidence: Confidence score (0-1)
            
        Returns:
            Tuple of (smoothed_prediction, avg_confidence, is_confirmed)
            is_confirmed: True if prediction repeated for entire window
        """
        self.prediction_history.append(prediction)
        self.confidence_history.append(confidence)
        
        # Return None if not enough history
        if len(self.prediction_history) < self.window_size:
            return None, np.mean(list(self.confidence_history)), False
        
        # Majority voting
        unique, counts = np.unique(list(self.prediction_history), return_counts=True)
        smoothed_pred = unique[np.argmax(counts)]
        
        # Check if prediction is confirmed (appears in all/most frames)
        is_confirmed = np.max(counts) >= self.window_size * 0.8  # 80% of frames
        
        avg_confidence = np.mean(list(self.confidence_history))
        
        return smoothed_pred, avg_confidence, is_confirmed
    
    def reset(self):
        """Reset the smoothing buffer"""
        self.prediction_history.clear()
        self.confidence_history.clear()


def extract_hand_landmarks(detection) -> Optional[np.ndarray]:
    """
    Extract 63 features (x, y, z coordinates of 21 landmarks) from hand detection.
    
    Args:
        detection: MediaPipe HandLandmarker detection result
        
    Returns:
        Normalized numpy array of shape (63,) or None if no hand detected
    """
    if not detection.hand_landmarks:
        return None
    
    landmarks = detection.hand_landmarks[0]
    
    # Extract x, y, z coordinates
    x_coords = []
    y_coords = []
    z_coords = []
    
    for landmark in landmarks:
        x_coords.append(landmark.x)
        y_coords.append(landmark.y)
        z_coords.append(landmark.z)
    
    # Normalize by subtracting minimum (translation invariance)
    x_min = min(x_coords)
    y_min = min(y_coords)
    z_min = min(z_coords)
    
    normalized_features = []
    for i, landmark in enumerate(landmarks):
        normalized_features.append(landmark.x - x_min)
        normalized_features.append(landmark.y - y_min)
        normalized_features.append(landmark.z - z_min)
    
    return np.array(normalized_features, dtype=np.float32)


def get_bounding_box(detection, frame_shape: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
    """
    Get bounding box coordinates for the detected hand.
    
    Args:
        detection: MediaPipe HandLandmarker detection result
        frame_shape: Shape of the frame (height, width, channels)
        
    Returns:
        Tuple of (x1, y1, x2, y2) bounding box coordinates
    """
    if not detection.hand_landmarks:
        return 0, 0, 0, 0
    
    landmarks = detection.hand_landmarks[0]
    H, W, _ = frame_shape
    
    x_coords = [landmark.x for landmark in landmarks]
    y_coords = [landmark.y for landmark in landmarks]
    
    x1 = max(0, int(min(x_coords) * W) - 10)
    y1 = max(0, int(min(y_coords) * H) - 10)
    x2 = min(W, int(max(x_coords) * W) + 10)
    y2 = min(H, int(max(y_coords) * H) + 10)
    
    return x1, y1, x2, y2


def draw_ui_elements(
    frame: np.ndarray,
    current_letter: str,
    sentence: str,
    confidence: float,
    fps: float,
    is_valid: bool,
    is_confirmed: bool
) -> np.ndarray:
    """
    Draw all UI elements on the frame.
    
    Args:
        frame: Input frame
        current_letter: Currently detected letter
        sentence: Sentence being constructed
        confidence: Confidence of current prediction
        fps: Frames per second
        is_valid: Whether detection is valid
        is_confirmed: Whether prediction is confirmed
        
    Returns:
        Annotated frame
    """
    H, W, _ = frame.shape
    frame_copy = frame.copy()
    
    # Title bar
    cv2.rectangle(frame_copy, (0, 0), (W, 60), (240, 240, 240), -1)
    cv2.putText(
        frame_copy,
        "Sign Language Detector",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 0),
        2
    )
    
    # FPS counter (top-left)
    cv2.putText(
        frame_copy,
        f"FPS: {fps:.1f}",
        (20, H - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )
    
    # Current letter detection (top-right, large)
    letter_color = (0, 255, 0) if is_valid else (0, 0, 255)  # Green or Red
    
    # Draw large current letter
    cv2.putText(
        frame_copy,
        current_letter,
        (W - 100, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        3,
        letter_color,
        3
    )
    
    # Confidence score below letter
    conf_text = f"Conf: {confidence:.2f}"
    conf_color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255) if confidence > 0.5 else (0, 0, 255)
    cv2.putText(
        frame_copy,
        conf_text,
        (W - 150, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        conf_color,
        1
    )
    
    # Confirmation indicator
    if is_confirmed:
        cv2.circle(frame_copy, (W - 30, 100), 8, (0, 255, 0), -1)
        cv2.putText(
            frame_copy,
            "✓",
            (W - 40, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )
    
    # Sentence display at bottom
    sentence_bg_height = 80
    cv2.rectangle(frame_copy, (0, H - sentence_bg_height), (W, H), (200, 200, 200), -1)
    
    sentence_text = f"Sentence: {sentence}"
    cv2.putText(
        frame_copy,
        sentence_text,
        (20, H - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )
    
    # Instructions
    instructions = [
        "Q: Quit | C: Clear | SPACE: Add Space"
    ]
    
    for idx, instruction in enumerate(instructions):
        cv2.putText(
            frame_copy,
            instruction,
            (20, 30 + idx * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (100, 100, 100),
            1
        )
    
    return frame_copy


def draw_hand_bbox(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    is_valid: bool
) -> np.ndarray:
    """
    Draw bounding box around detected hand.
    
    Args:
        frame: Input frame
        x1, y1, x2, y2: Bounding box coordinates
        is_valid: Whether detection is valid (determines color)
        
    Returns:
        Frame with bounding box drawn
    """
    color = (0, 255, 0) if is_valid else (0, 0, 255)  # Green or Red
    thickness = 3
    
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    return frame


def get_label_dict() -> Dict[int, str]:
    """
    Get mapping from class indices to labels.
    
    Returns:
        Dictionary mapping class index to label
    """
    labels = {}
    
    # A-Z: 0-25
    for i in range(26):
        labels[i] = chr(ord('A') + i)
    
    # Special gestures
    labels[26] = "SPACE"
    labels[27] = "DELETE"
    
    return labels


def get_reverse_label_dict() -> Dict[str, int]:
    """
    Get reverse mapping from labels to class indices.
    
    Returns:
        Dictionary mapping label to class index
    """
    labels = get_label_dict()
    return {v: k for k, v in labels.items()}


def process_gesture(sentence: str, gesture: str) -> str:
    """
    Process special gestures (SPACE, DELETE).
    
    Args:
        sentence: Current sentence
        gesture: Detected gesture (letter, SPACE, or DELETE)
        
    Returns:
        Updated sentence
    """
    if gesture == "SPACE":
        # Add space if last character isn't already a space
        if sentence and not sentence.endswith(" "):
            return sentence + " "
        return sentence
    
    elif gesture == "DELETE":
        # Remove last character
        if len(sentence) > 0:
            return sentence[:-1]
        return sentence
    
    else:
        # Regular letter - add it
        return sentence + gesture


class FrameRateCounter:
    """Calculate FPS in real-time"""
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
    
    def update(self) -> float:
        """
        Update frame counter and return current FPS.
        
        Returns:
            Current frames per second
        """
        import time
        current_time = time.time()
        self.frame_times.append(current_time)
        
        if len(self.frame_times) < 2:
            return 0.0
        
        elapsed = self.frame_times[-1] - self.frame_times[0]
        fps = (len(self.frame_times) - 1) / elapsed if elapsed > 0 else 0.0
        
        return fps
