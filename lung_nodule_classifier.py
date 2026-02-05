import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder, StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from torch.optim.lr_scheduler import ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Force CUDA initialization
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    # Enable CUDA optimizations
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

class LungNoduleDataset(Dataset):
    """Custom Dataset class for lung nodule CT scans"""
    
    def __init__(self, image_paths, labels, characteristics_df=None, transform=None, mode='train'):
        self.image_paths = image_paths
        self.labels = labels
        self.characteristics_df = characteristics_df
        self.transform = transform
        self.mode = mode
        
        # Define nodule characteristics columns
        self.characteristic_columns = [
            'malignancy', 'calcification', 'subtlety', 'sphericity', 
            'margin', 'lobulation', 'spiculation', 'texture', 'internalStructure'
        ]
        
        # Prepare characteristics data
        self.prepare_characteristics()
    
    def prepare_characteristics(self):
        """Prepare and encode nodule characteristics"""
        self.characteristics_data = []
        
        for idx, (img_path, label) in enumerate(zip(self.image_paths, self.labels)):
            if label == 1 and self.characteristics_df is not None:  # Only for nodule cases
                # Try to find matching characteristics in CSV
                img_name = os.path.basename(img_path)
                matching_rows = self.characteristics_df[self.characteristics_df['image_path'].str.contains(img_name.split('.')[0], na=False)]
                
                if not matching_rows.empty:
                    # Use first matching row
                    row = matching_rows.iloc[0]
                    char_vector = []
                    for col in self.characteristic_columns:
                        value = row[col] if col in row else 0
                        if pd.isna(value):
                            char_vector.append(0)  # Default value for missing data
                        else:
                            char_vector.append(int(value))
                    self.characteristics_data.append(char_vector)
                else:
                    # No matching characteristics found, use zeros
                    self.characteristics_data.append([0] * len(self.characteristic_columns))
            else:
                # For non-nodule cases, append zeros
                self.characteristics_data.append([0] * len(self.characteristic_columns))
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Get image path and label
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load and preprocess image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        # Get characteristics
        characteristics = torch.tensor(self.characteristics_data[idx], dtype=torch.float32)
        
        return image, torch.tensor(label, dtype=torch.long), characteristics

class LungNoduleClassifier(nn.Module):
    """Multi-task CNN for nodule detection and characteristic prediction"""
    
    def __init__(self, num_characteristics=9, pretrained=True):
        super(LungNoduleClassifier, self).__init__()
        
        # Load pre-trained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Remove the final classification layer
        self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Get the number of features from ResNet50
        num_features = self.backbone.fc.in_features
        
        # Binary classification head (nodule vs no nodule)
        self.binary_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )
        
        # Characteristics prediction head (for nodule cases)
        self.characteristics_predictor = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_characteristics)
        )
    
    def forward(self, x):
        # Extract features
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        
        # Binary classification
        binary_output = self.binary_classifier(features)
        
        # Characteristics prediction
        characteristics_output = self.characteristics_predictor(features)
        
        return binary_output, characteristics_output

class LungNoduleTrainer:
    """Training and evaluation pipeline for lung nodule classification"""
    
    def __init__(self, model, device, train_loader, val_loader, test_loader):
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # Loss functions
        self.binary_criterion = nn.CrossEntropyLoss()
        self.characteristics_criterion = nn.MSELoss()
        
        # Optimizer and scheduler
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', patience=5, factor=0.5)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels, characteristics) in enumerate(self.train_loader):
            images, labels, characteristics = images.to(self.device), labels.to(self.device), characteristics.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            binary_output, char_output = self.model(images)
            
            # Calculate losses
            binary_loss = self.binary_criterion(binary_output, labels)
            
            # Only calculate characteristics loss for nodule cases
            nodule_mask = labels == 1
            if nodule_mask.sum() > 0:
                char_loss = self.characteristics_criterion(char_output[nodule_mask], characteristics[nodule_mask])
            else:
                char_loss = torch.tensor(0.0, device=self.device)
            
            # Combined loss
            total_batch_loss = binary_loss + 0.5 * char_loss
            
            # Backward pass
            total_batch_loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += total_batch_loss.item()
            _, predicted = binary_output.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 50 == 0:
                print(f'Batch {batch_idx}/{len(self.train_loader)}, Loss: {total_batch_loss.item():.4f}')
        
        epoch_loss = total_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels, characteristics in self.val_loader:
                images, labels, characteristics = images.to(self.device), labels.to(self.device), characteristics.to(self.device)
                
                # Forward pass
                binary_output, char_output = self.model(images)
                
                # Calculate losses
                binary_loss = self.binary_criterion(binary_output, labels)
                
                # Only calculate characteristics loss for nodule cases
                nodule_mask = labels == 1
                if nodule_mask.sum() > 0:
                    char_loss = self.characteristics_criterion(char_output[nodule_mask], characteristics[nodule_mask])
                else:
                    char_loss = torch.tensor(0.0, device=self.device)
                
                # Combined loss
                total_batch_loss = binary_loss + 0.5 * char_loss
                
                # Statistics
                total_loss += total_batch_loss.item()
                _, predicted = binary_output.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = total_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs=50):
        """Complete training pipeline"""
        print("Starting training...")
        best_val_acc = 0
        
        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate_epoch()
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Save history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'final_lung_nodule_model.pth')
                print(f'New best model saved with validation accuracy: {val_acc:.2f}%')
        
        print(f'\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%')
    
    def evaluate(self):
        """Evaluate model on test set"""
        print("Evaluating on test set...")
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        all_char_predictions = []
        all_char_labels = []
        
        with torch.no_grad():
            for images, labels, characteristics in self.test_loader:
                images, labels, characteristics = images.to(self.device), labels.to(self.device), characteristics.to(self.device)
                
                binary_output, char_output = self.model(images)
                _, predicted = binary_output.max(1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # For nodule cases, collect characteristics predictions
                nodule_mask = labels == 1
                if nodule_mask.sum() > 0:
                    all_char_predictions.extend(char_output[nodule_mask].cpu().numpy())
                    all_char_labels.extend(characteristics[nodule_mask].cpu().numpy())
        
        # Binary classification metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='weighted')
        
        print(f"\nBinary Classification Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Detailed classification report
        print("\nDetailed Classification Report:")
        print(classification_report(all_labels, all_predictions, target_names=['No Nodule', 'Nodule']))
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Nodule', 'Nodule'], yticklabels=['No Nodule', 'Nodule'])
        plt.title('Confusion Matrix - Binary Classification')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Characteristics evaluation (for nodule cases)
        if len(all_char_predictions) > 0:
            char_predictions = np.array(all_char_predictions)
            char_labels = np.array(all_char_labels)
            
            # Calculate MSE for each characteristic
            char_names = ['malignancy', 'calcification', 'subtlety', 'sphericity', 
                         'margin', 'lobulation', 'spiculation', 'texture', 'internalStructure']
            
            print(f"\nCharacteristics Prediction Results (MSE):")
            for i, char_name in enumerate(char_names):
                mse = np.mean((char_predictions[:, i] - char_labels[:, i]) ** 2)
                print(f"{char_name}: {mse:.4f}")
        
        return accuracy, precision, recall, f1
    
    def plot_training_history(self):
        """Plot training and validation curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        ax1.plot(self.train_losses, label='Training Loss', color='blue')
        ax1.plot(self.val_losses, label='Validation Loss', color='red')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curves
        ax2.plot(self.train_accuracies, label='Training Accuracy', color='blue')
        ax2.plot(self.val_accuracies, label='Validation Accuracy', color='red')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

class LungNoduleInference:
    """Inference pipeline for lung nodule classification"""
    
    def __init__(self, model_path, device):
        self.device = device
        self.model = LungNoduleClassifier()
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()
        
        # Define transforms for inference
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Characteristic names
        self.char_names = [
            'malignancy', 'calcification', 'subtlety', 'sphericity', 
            'margin', 'lobulation', 'spiculation', 'texture', 'internalStructure'
        ]
    
    def predict(self, image_path):
        """Predict nodule presence and characteristics for a single image"""
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                binary_output, char_output = self.model(image_tensor)
                
                # Get binary prediction
                binary_prob = torch.softmax(binary_output, dim=1)
                binary_pred = torch.argmax(binary_output, dim=1).item()
                confidence = binary_prob[0][binary_pred].item()
                
                result = {
                    'has_nodule': bool(binary_pred),
                    'confidence': confidence,
                    'characteristics': {}
                }
                
                # If nodule is detected, predict characteristics
                if binary_pred == 1:
                    char_predictions = char_output[0].cpu().numpy()
                    for i, char_name in enumerate(self.char_names):
                        # Round to nearest integer (as characteristics are typically scored 1-5)
                        char_value = max(1, min(5, round(char_predictions[i])))
                        result['characteristics'][char_name] = char_value
                
                return result
                
        except Exception as e:
            print(f"Error during inference: {e}")
            return None
    
    def visualize_prediction(self, image_path, prediction):
        """Visualize prediction results"""
        image = Image.open(image_path)
        
        plt.figure(figsize=(12, 8))
        
        # Display image
        plt.subplot(1, 2, 1)
        plt.imshow(image)
        plt.title(f"CT Scan Image\nPrediction: {'Nodule' if prediction['has_nodule'] else 'No Nodule'}\nConfidence: {prediction['confidence']:.3f}")
        plt.axis('off')
        
        # Display characteristics (if nodule detected)
        plt.subplot(1, 2, 2)
        if prediction['has_nodule'] and prediction['characteristics']:
            char_names = list(prediction['characteristics'].keys())
            char_values = list(prediction['characteristics'].values())
            
            bars = plt.barh(char_names, char_values, color='skyblue')
            plt.xlabel('Predicted Score (1-5)')
            plt.title('Predicted Nodule Characteristics')
            plt.xlim(0, 6)
            
            # Add value labels on bars
            for bar, value in zip(bars, char_values):
                plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                        str(value), va='center')
        else:
            plt.text(0.5, 0.5, 'No nodule detected\nNo characteristics to display', 
                    ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f'prediction_{os.path.basename(image_path)}.png', dpi=300, bbox_inches='tight')
        plt.show()

def load_and_preprocess_data(base_path, csv_path):
    """Load and preprocess the dataset from folder structure"""
    print("Loading dataset from folder structure...")
    
    # Load CSV for characteristics
    characteristics_df = None
    if os.path.exists(csv_path):
        characteristics_df = pd.read_csv(csv_path)
        print(f"Loaded characteristics CSV with {len(characteristics_df)} rows")
    
    # Define paths for Label_0 and Label_1 folders
    label_0_path = os.path.join(base_path, "Label_0")
    label_1_path = os.path.join(base_path, "Label_1")
    
    image_paths = []
    labels = []
    
    # Load images from Label_0 folder (no nodules)
    if os.path.exists(label_0_path):
        label_0_images = [f for f in os.listdir(label_0_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for img_name in label_0_images:
            img_path = os.path.join(label_0_path, img_name)
            if os.path.exists(img_path):
                image_paths.append(img_path)
                labels.append(0)
        print(f"Loaded {len(label_0_images)} images from Label_0 folder")
    
    # Load images from Label_1 folder (with nodules)
    if os.path.exists(label_1_path):
        label_1_images = [f for f in os.listdir(label_1_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for img_name in label_1_images:
            img_path = os.path.join(label_1_path, img_name)
            if os.path.exists(img_path):
                image_paths.append(img_path)
                labels.append(1)
        print(f"Loaded {len(label_1_images)} images from Label_1 folder")
    
    if not image_paths:
        raise ValueError("No images found in Label_0 or Label_1 folders!")
    
    print(f"Total dataset: {len(image_paths)} images")
    print(f"Positive cases (nodules): {sum(labels)}")
    print(f"Negative cases (no nodules): {len(labels) - sum(labels)}")
    
    return image_paths, labels, characteristics_df

def create_data_loaders(image_paths, labels, characteristics_df, batch_size=32, test_size=0.3, val_size=0.5):
    """Create train, validation, and test data loaders"""
    
    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(10),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Convert to arrays for easier handling
    image_paths = np.array(image_paths)
    labels = np.array(labels)
    
    # Split data
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths, labels, test_size=test_size, random_state=42, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=val_size, random_state=42, stratify=temp_labels
    )
    
    print(f"Train set: {len(train_paths)} images")
    print(f"Validation set: {len(val_paths)} images")
    print(f"Test set: {len(test_paths)} images")
    
    # Create datasets
    train_dataset = LungNoduleDataset(train_paths.tolist(), train_labels.tolist(), characteristics_df, transform=train_transform, mode='train')
    val_dataset = LungNoduleDataset(val_paths.tolist(), val_labels.tolist(), characteristics_df, transform=val_test_transform, mode='val')
    test_dataset = LungNoduleDataset(test_paths.tolist(), test_labels.tolist(), characteristics_df, transform=val_test_transform, mode='test')
    
    # Create data loaders with reduced num_workers for GPU compatibility
    num_workers = 0 if torch.cuda.is_available() else 2  # Use 0 workers for CUDA to avoid issues
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    
    return train_loader, val_loader, test_loader, test_paths

def main():
    """Main training and evaluation pipeline"""
    
    # Configuration
    BASE_PATH = "LIDC_PNG_LABELED"
    CSV_PATH = os.path.join(BASE_PATH, "lidc_labeled_extended.csv")
    BATCH_SIZE = 16  # Reduced batch size for RTX 3050 Ti
    NUM_EPOCHS = 50
    
    # Check if CUDA is available and force GPU usage
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        # Clear GPU cache
        torch.cuda.empty_cache()
    else:
        device = torch.device('cpu')
        print("CUDA not available, using CPU")
    
    # Load and preprocess data
    image_paths, labels, characteristics_df = load_and_preprocess_data(BASE_PATH, CSV_PATH)
    
    # Create data loaders
    train_loader, val_loader, test_loader, test_paths = create_data_loaders(
        image_paths, labels, characteristics_df, BATCH_SIZE
    )
    
    # Initialize model
    model = LungNoduleClassifier(num_characteristics=9, pretrained=True)
    
    # Move model to GPU immediately
    model = model.to(device)
    
    # Print model device to confirm GPU usage
    print(f"Model is on device: {next(model.parameters()).device}")
    
    # Initialize trainer
    trainer = LungNoduleTrainer(model, device, train_loader, val_loader, test_loader)
    
    # Train model
    trainer.train(NUM_EPOCHS)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Load best model for evaluation
    model.load_state_dict(torch.load('final_lung_nodule_model.pth', map_location=device))
    model.to(device)
    trainer.model = model
    
    # Evaluate model
    accuracy, precision, recall, f1 = trainer.evaluate()
    
    # Initialize inference pipeline
    inference = LungNoduleInference('final_lung_nodule_model.pth', device)
    
    # Test inference on a few examples
    print("\nTesting inference on sample images...")
    sample_paths = np.random.choice(test_paths, min(3, len(test_paths)), replace=False)
    
    for img_path in sample_paths:
        if os.path.exists(img_path):
            print(f"\nProcessing: {img_path}")
            prediction = inference.predict(img_path)
            if prediction:
                print(f"Has nodule: {prediction['has_nodule']}")
                print(f"Confidence: {prediction['confidence']:.3f}")
                if prediction['has_nodule']:
                    print("Characteristics:")
                    for char, value in prediction['characteristics'].items():
                        print(f"  {char}: {value}")
                
                # Visualize prediction
                inference.visualize_prediction(img_path, prediction)
    
    print("\nPipeline completed successfully!")
    print("Generated files:")
    print("- final_lung_nodule_model.pth (trained model)")
    print("- training_history.png (training curves)")
    print("- confusion_matrix.png (evaluation results)")
    print("- prediction_*.png (sample predictions)")

if __name__ == "__main__":
    main()
