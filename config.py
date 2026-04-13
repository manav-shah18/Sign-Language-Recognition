"""
Configuration file for Sign Language Recognition System
Centralized settings for easy customization
"""

from dataclasses import dataclass
from typing import Dict


@dataclass
class DatasetConfig:
    """Dataset creation configuration"""
    
    # Directory paths
    DATA_DIR: str = "./data"
    OUTPUT_PICKLE: str = "data.pickle"
    MEDIAPIPE_MODEL_PATH: str = "hand_landmarker.task"
    
    # Dataset parameters
    NUM_CLASSES: int = 28  # A-Z (26) + SPACE (1) + DELETE (1)
    FEATURE_DIMENSION: int = 63  # 21 landmarks × 3 (x, y, z)
    EXPECTED_LANDMARKS: int = 21
    
    def __post_init__(self):
        """Validate configuration"""
        assert self.NUM_CLASSES == 28, "System designed for 28 classes"
        assert self.FEATURE_DIMENSION == 63, "System expects 63 features"


@dataclass
class TrainingConfig:
    """Model training configuration"""
    
    # File paths
    DATASET_FILE: str = "data.pickle"
    MODEL_OUTPUT_FILE: str = "model.p"
    
    # RandomForest parameters
    N_ESTIMATORS: int = 100  # Number of trees
    MAX_DEPTH: int = 20  # Maximum tree depth
    MIN_SAMPLES_SPLIT: int = 2
    MIN_SAMPLES_LEAF: int = 1
    RANDOM_STATE: int = 42
    N_JOBS: int = -1  # Use all CPU cores
    
    # Training/testing
    TEST_SIZE: float = 0.2
    VALIDATION_FOLDS: int = 5
    STRATIFIED: bool = True
    
    # Evaluation
    COMPUTE_FEATURE_IMPORTANCE: bool = True
    TOP_N_FEATURES: int = 10


@dataclass
class InferenceConfig:
    """Real-time inference configuration"""
    
    # File paths
    MODEL_FILE: str = "model.p"
    MEDIAPIPE_MODEL: str = "hand_landmarker.task"
    
    # Prediction parameters
    CONFIDENCE_THRESHOLD: float = 0.6  # Min confidence to accept (0.0-1.0)
    SMOOTHING_WINDOW: int = 5  # Frames for majority voting
    CONFIRMATION_FRAMES: int = 3  # Frames needed for confirmation
    
    # Camera settings
    CAMERA_ID: int = 0
    CAMERA_WIDTH: int = 1280
    CAMERA_HEIGHT: int = 720
    
    # UI settings
    DISPLAY_FPS: bool = True
    DISPLAY_CONFIDENCE: bool = True
    DISPLAY_INSTRUCTIONS: bool = True
    
    # Feature visualization
    SHOW_BOUNDING_BOX: bool = True
    BOX_COLOR_VALID: tuple = (0, 255, 0)  # Green (BGR)
    BOX_COLOR_INVALID: tuple = (0, 0, 255)  # Red (BGR)
    
    # Audio feedback
    ENABLE_AUDIO: bool = True
    AUDIO_FREQUENCY: int = 1000  # Hz
    AUDIO_DURATION: int = 100  # ms
    
    # Output settings
    SAVE_SENTENCES: bool = True
    OUTPUT_DIR: str = "./"
    
    # Performance
    TARGET_FPS: int = 30
    SKIP_FRAMES: int = 0  # Skip N frames for faster processing


@dataclass
class UIConfig:
    """User interface configuration"""
    
    # Window settings
    WINDOW_NAME: str = "Sign Language Recognition"
    FULLSCREEN: bool = False
    
    # Colors (BGR format for OpenCV)
    COLOR_BG_TITLE: tuple = (240, 240, 240)
    COLOR_BG_SENTENCE: tuple = (200, 200, 200)
    COLOR_TEXT_TITLE: tuple = (0, 0, 0)
    COLOR_TEXT_NORMAL: tuple = (0, 0, 0)
    COLOR_TEXT_VALID: tuple = (0, 255, 0)
    COLOR_TEXT_INVALID: tuple = (0, 0, 255)
    COLOR_TEXT_WARNING: tuple = (0, 165, 255)
    
    # Fonts
    FONT_FACE: int = 2  # cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE_TITLE: float = 1.2
    FONT_SCALE_LETTER: float = 3.0
    FONT_SCALE_NORMAL: float = 0.8
    FONT_SCALE_SMALL: float = 0.6
    FONT_THICKNESS_NORMAL: int = 2
    FONT_THICKNESS_THIN: int = 1
    
    # UI dimensions
    TITLE_BAR_HEIGHT: int = 60
    SENTENCE_BAR_HEIGHT: int = 80
    LETTER_SIZE: int = 100
    LETTER_OFFSET_X: int = 100
    LETTER_OFFSET_Y: int = 100


@dataclass
class ImageCollectionConfig:
    """Image collection configuration"""
    
    # Data directory
    DATA_DIR: str = "./data"
    
    # Collection parameters
    IMAGES_PER_CLASS: int = 100
    
    # Camera settings
    CAMERA_ID: int = 0
    CAMERA_WIDTH: int = 1280
    CAMERA_HEIGHT: int = 720
    
    # Image formats
    SUPPORTED_FORMATS: tuple = ('.jpg', '.jpeg', '.png', '.bmp')
    IMAGE_FORMAT: str = '.jpg'
    
    # UI
    WINDOW_NAME: str = "Image Collection"


class Config:
    """Main configuration class with all settings"""
    
    DATASET = DatasetConfig()
    TRAINING = TrainingConfig()
    INFERENCE = InferenceConfig()
    UI = UIConfig()
    COLLECTION = ImageCollectionConfig()
    
    # Class labels mapping
    @staticmethod
    def get_labels() -> Dict[int, str]:
        """Get class index to label mapping"""
        labels = {}
        
        # A-Z: indices 0-25
        for i in range(26):
            labels[i] = chr(ord('A') + i)
        
        # Special gestures
        labels[26] = "SPACE"
        labels[27] = "DELETE"
        
        return labels
    
    @staticmethod
    def get_reverse_labels() -> Dict[str, int]:
        """Get label to class index mapping"""
        forward = Config.get_labels()
        return {v: k for k, v in forward.items()}
    
    @staticmethod
    def print_config():
        """Print all configuration settings"""
        print("\n" + "=" * 70)
        print("Configuration Summary")
        print("=" * 70)
        
        print("\n[DATASET]")
        print(f"  Data directory: {Config.DATASET.DATA_DIR}")
        print(f"  Classes: {Config.DATASET.NUM_CLASSES}")
        print(f"  Features per sample: {Config.DATASET.FEATURE_DIMENSION}")
        
        print("\n[TRAINING]")
        print(f"  Trees: {Config.TRAINING.N_ESTIMATORS}")
        print(f"  Max depth: {Config.TRAINING.MAX_DEPTH}")
        print(f"  Test size: {Config.TRAINING.TEST_SIZE*100:.0f}%")
        print(f"  CV folds: {Config.TRAINING.VALIDATION_FOLDS}")
        
        print("\n[INFERENCE]")
        print(f"  Confidence threshold: {Config.INFERENCE.CONFIDENCE_THRESHOLD}")
        print(f"  Smoothing window: {Config.INFERENCE.SMOOTHING_WINDOW} frames")
        print(f"  Confirmation frames: {Config.INFERENCE.CONFIRMATION_FRAMES}")
        print(f"  Camera: {Config.INFERENCE.CAMERA_ID}")
        
        print("\n[UI]")
        print(f"  Window: {Config.UI.WINDOW_NAME}")
        print(f"  Font scale (letter): {Config.UI.FONT_SCALE_LETTER}")
        
        print("\n" + "=" * 70)


# Quick access to configurations
DATASET_CONFIG = Config.DATASET
TRAINING_CONFIG = Config.TRAINING
INFERENCE_CONFIG = Config.INFERENCE
UI_CONFIG = Config.UI
COLLECTION_CONFIG = Config.COLLECTION


if __name__ == "__main__":
    # Print configuration when run directly
    Config.print_config()
    
    # Show labels
    print("\nClass Labels:")
    for idx, label in Config.get_labels().items():
        print(f"  {idx:2d}: {label}")
