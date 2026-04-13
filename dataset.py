"""
Dataset preparation for Sign Language Recognition
- Load images from organized directories
- Extract 63 features (x, y, z of 21 landmarks) using MediaPipe
- Handle data validation
"""

import os
import pickle
import cv2
import numpy as np
from typing import Tuple, List, Dict
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils import extract_hand_landmarks, get_label_dict


class SignLanguageDataset:
    """Handles dataset creation and management for sign language recognition"""
    
    def __init__(self, data_dir: str = "./data", model_path: str = "hand_landmarker.task"):
        """
        Initialize dataset handler.
        
        Args:
            data_dir: Directory containing subdirectories for each class
            model_path: Path to MediaPipe hand landmarker model
        """
        self.data_dir = data_dir
        self.model_path = model_path
        self.detector = self._setup_detector()
        self.label_dict = get_label_dict()
        
    def _setup_detector(self) -> vision.HandLandmarker:
        """Setup MediaPipe HandLandmarker detector"""
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1
        )
        return vision.HandLandmarker.create_from_options(options)
    
    def create_dataset(self, output_file: str = "data.pickle") -> Tuple[int, int]:
        """
        Create dataset from images in data_dir.
        Expected structure: data_dir/class_id/image_files.jpg
        
        Args:
            output_file: Path to save pickled dataset
            
        Returns:
            Tuple of (num_samples, num_skipped) - samples created and skipped
        """
        data = []
        labels = []
        skipped = 0
        
        print("Creating dataset from images...")
        print(f"Data directory: {self.data_dir}")
        
        # Check if data directory exists
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        # Iterate through class directories
        for class_dir in sorted(os.listdir(self.data_dir)):
            class_path = os.path.join(self.data_dir, class_dir)
            
            if not os.path.isdir(class_path):
                continue
            
            try:
                class_id = int(class_dir)
            except ValueError:
                print(f"Skipping non-numeric directory: {class_dir}")
                continue
            
            # Get class label
            class_label = self.label_dict.get(class_id, f"Class_{class_id}")
            
            print(f"\nProcessing class {class_id} ({class_label})")
            class_samples = 0
            class_skipped = 0
            
            # Process each image in the class directory
            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)
                
                # Skip non-image files
                if not img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    continue
                
                try:
                    # Load image
                    img = cv2.imread(img_path)
                    if img is None:
                        class_skipped += 1
                        continue
                    
                    # Convert BGR to RGB for MediaPipe
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Create MediaPipe image
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=img_rgb
                    )
                    
                    # Detect hand landmarks
                    detection = self.detector.detect(mp_image)
                    
                    # Extract features if hand detected
                    features = extract_hand_landmarks(detection)
                    
                    if features is not None:
                        data.append(features)
                        labels.append(class_id)
                        class_samples += 1
                    else:
                        class_skipped += 1
                
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    class_skipped += 1
            
            print(f"  Processed: {class_samples} samples, Skipped: {class_skipped}")
            skipped += class_skipped
        
        # Save dataset
        dataset_dict = {
            "data": np.array(data, dtype=np.float32),
            "labels": np.array(labels, dtype=np.int32)
        }
        
        with open(output_file, "wb") as f:
            pickle.dump(dataset_dict, f)
        
        print(f"\n✓ Dataset created successfully!")
        print(f"  Total samples: {len(data)}")
        print(f"  Skipped: {skipped}")
        print(f"  Saved to: {output_file}")
        
        return len(data), skipped
    
    def load_dataset(self, pickle_file: str = "data.pickle") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load dataset from pickle file.
        
        Args:
            pickle_file: Path to pickle file
            
        Returns:
            Tuple of (data, labels) numpy arrays
        """
        if not os.path.exists(pickle_file):
            raise FileNotFoundError(f"Dataset file not found: {pickle_file}")
        
        with open(pickle_file, "rb") as f:
            dataset_dict = pickle.load(f)
        
        return dataset_dict["data"], dataset_dict["labels"]
    
    @staticmethod
    def analyze_dataset(data: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Analyze dataset statistics.
        
        Args:
            data: Feature array
            labels: Label array
            
        Returns:
            Dictionary with dataset statistics
        """
        unique_labels, counts = np.unique(labels, return_counts=True)
        label_dict = get_label_dict()
        
        stats = {
            "total_samples": len(data),
            "num_classes": len(unique_labels),
            "feature_dimension": data.shape[1],
            "class_distribution": {}
        }
        
        for label_id, count in zip(unique_labels, counts):
            label_name = label_dict.get(label_id, f"Class_{label_id}")
            stats["class_distribution"][label_name] = count
        
        return stats


def create_dataset_interactive():
    """Interactive function to create dataset from images"""
    print("=" * 60)
    print("Sign Language Dataset Creator")
    print("=" * 60)
    
    # Get data directory
    data_dir = input("\nEnter data directory path (default: ./data): ").strip()
    if not data_dir:
        data_dir = "./data"
    
    # Get model path
    model_path = input("Enter hand_landmarker.task path (default: ./hand_landmarker.task): ").strip()
    if not model_path:
        model_path = "./hand_landmarker.task"
    
    # Create dataset
    dataset = SignLanguageDataset(data_dir=data_dir, model_path=model_path)
    
    try:
        num_samples, num_skipped = dataset.create_dataset()
        
        # Analyze dataset
        data, labels = dataset.load_dataset()
        stats = dataset.analyze_dataset(data, labels)
        
        print("\n" + "=" * 60)
        print("Dataset Statistics:")
        print("=" * 60)
        print(f"Total samples: {stats['total_samples']}")
        print(f"Number of classes: {stats['num_classes']}")
        print(f"Feature dimension: {stats['feature_dimension']}")
        print("\nClass Distribution:")
        for class_name, count in sorted(stats['class_distribution'].items()):
            print(f"  {class_name:10s}: {count:4d} samples")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    create_dataset_interactive()
