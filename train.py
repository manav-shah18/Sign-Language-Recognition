"""
Training script for Sign Language Recognition classifier
- Train RandomForest on hand landmark features
- Evaluate with cross-validation
- Save trained model
"""

import pickle
import numpy as np
from typing import Tuple, Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

from dataset import SignLanguageDataset
from utils import get_label_dict


class SignLanguageClassifier:
    """Train and manage sign language classifier"""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 20,
        random_state: int = 42
    ):
        """
        Initialize classifier.
        
        Args:
            n_estimators: Number of trees in RandomForest
            max_depth: Maximum depth of trees
            random_state: Random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model = None
        self.label_dict = get_label_dict()
        self.reverse_label_dict = {v: k for k, v in self.label_dict.items()}
    
    def train(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        test_size: float = 0.2,
        cv_folds: int = 5
    ) -> Dict:
        """
        Train the classifier.
        
        Args:
            data: Feature array of shape (n_samples, n_features)
            labels: Label array of shape (n_samples,)
            test_size: Fraction of data to use for testing
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary with training metrics
        """
        print("=" * 60)
        print("Training Sign Language Classifier")
        print("=" * 60)
        
        # Split data
        print(f"\nSplitting data: {(1-test_size)*100:.0f}% train, {test_size*100:.0f}% test")
        x_train, x_test, y_train, y_test = train_test_split(
            data, labels,
            test_size=test_size,
            shuffle=True,
            stratify=labels,
            random_state=self.random_state
        )
        
        print(f"Training samples: {len(x_train)}")
        print(f"Testing samples: {len(x_test)}")
        
        # Create and train model
        print(f"\nTraining RandomForest with {self.n_estimators} trees...")
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=1
        )
        
        self.model.fit(x_train, y_train)
        print("✓ Training complete!")
        
        # Evaluate on test set
        print("\n" + "=" * 60)
        print("Test Set Evaluation")
        print("=" * 60)
        
        y_pred = self.model.predict(x_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Accuracy: {test_accuracy*100:.2f}%")
        
        # Detailed metrics per class
        print("\nPer-Class Metrics:")
        print("-" * 60)
        
        precision = precision_score(y_test, y_pred, average=None, zero_division=0)
        recall = recall_score(y_test, y_pred, average=None, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
        
        for class_id in sorted(np.unique(labels)):
            class_name = self.label_dict.get(class_id, f"Class_{class_id}")
            print(f"{class_name:10s} - Precision: {precision[class_id]:.3f}, "
                  f"Recall: {recall[class_id]:.3f}, F1: {f1[class_id]:.3f}")
        
        # Cross-validation
        print("\n" + "=" * 60)
        print(f"Cross-Validation ({cv_folds} folds)")
        print("=" * 60)
        
        cv_scores = cross_val_score(self.model, data, labels, cv=cv_folds)
        print(f"CV Scores: {cv_scores}")
        print(f"Mean CV Accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")
        
        # Feature importance
        print("\n" + "=" * 60)
        print("Top 10 Important Features")
        print("=" * 60)
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]
        
        for i, idx in enumerate(indices, 1):
            landmark_id = idx // 3
            coord_type = ['X', 'Y', 'Z'][idx % 3]
            importance = importances[idx]
            print(f"{i:2d}. Landmark {landmark_id:2d} ({coord_type}): {importance:.4f}")
        
        metrics = {
            "accuracy": test_accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "x_train": x_train,
            "x_test": x_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred
        }
        
        return metrics
    
    def evaluate(self, data: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Evaluate model on given data.
        
        Args:
            data: Feature array
            labels: Label array
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet")
        
        y_pred = self.model.predict(data)
        
        accuracy = accuracy_score(labels, y_pred)
        precision = precision_score(labels, y_pred, average='macro', zero_division=0)
        recall = recall_score(labels, y_pred, average='macro', zero_division=0)
        f1 = f1_score(labels, y_pred, average='macro', zero_division=0)
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "predictions": y_pred
        }
    
    def predict(self, features: np.ndarray) -> Tuple[int, float]:
        """
        Predict class and confidence.
        
        Args:
            features: Feature array of shape (63,) or (n_samples, 63)
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet")
        
        # Handle single sample
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)
        
        predicted_class = predictions[0]
        confidence = np.max(probabilities[0])
        
        return int(predicted_class), float(confidence)
    
    def save(self, model_path: str = "model.p"):
        """
        Save trained model to file.
        
        Args:
            model_path: Path to save model
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet")
        
        model_dict = {
            "model": self.model,
            "label_dict": self.label_dict
        }
        
        with open(model_path, "wb") as f:
            pickle.dump(model_dict, f)
        
        print(f"✓ Model saved to {model_path}")
    
    def load(self, model_path: str = "model.p"):
        """
        Load trained model from file.
        
        Args:
            model_path: Path to model file
        """
        with open(model_path, "rb") as f:
            model_dict = pickle.load(f)
        
        self.model = model_dict["model"]
        self.label_dict = model_dict.get("label_dict", get_label_dict())
        
        print(f"✓ Model loaded from {model_path}")


def train_interactive():
    """Interactive training script"""
    print("=" * 60)
    print("Sign Language Classifier Training")
    print("=" * 60)
    
    # Load dataset
    print("\nLoading dataset...")
    dataset_path = input("Enter dataset pickle file path (default: data.pickle): ").strip()
    if not dataset_path:
        dataset_path = "data.pickle"
    
    try:
        dataset = SignLanguageDataset()
        data, labels = dataset.load_dataset(dataset_path)
        
        # Show dataset info
        stats = dataset.analyze_dataset(data, labels)
        print(f"\nDataset loaded: {stats['total_samples']} samples, {stats['num_classes']} classes")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    # Create and train classifier
    classifier = SignLanguageClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42
    )
    
    metrics = classifier.train(data, labels, test_size=0.2, cv_folds=5)
    
    # Save model
    save_choice = input("\nSave model? (y/n, default: y): ").strip().lower()
    if save_choice != 'n':
        model_path = input("Enter model save path (default: model.p): ").strip()
        if not model_path:
            model_path = "model.p"
        classifier.save(model_path)
    
    print("\n✓ Training complete!")


if __name__ == "__main__":
    train_interactive()
