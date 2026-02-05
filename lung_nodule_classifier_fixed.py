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
    
    def __init__(self, dataframe, transform=None, mode='train'):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.mode = mode
        
        # Define nodule characteristics columns (matching the new CSV structure)
        self.characteristic_columns = [
            'malignancy_mean', 'calcification_mean', 'subtlety_mean', 'sphericity_mean', 
            'margin_mean', 'lobulation_mean', 'spiculation_mean', 'texture_mean', 'internalStructure_mean'
        ]
        
        # Prepare characteristics data
        self.prepare_characteristics()
    
    def prepare_characteristics(self):
        """Prepare and encode nodule characteristics"""
        self.characteristics_data = []
        
        for idx, row in self.dataframe.iterrows():
            if row['label'] == 1:  # Only for nodule cases
                char_vector = []
                for col in self.characteristic_columns:
                    value = row[col] if col in row and pd.notna(row[col]) else 0
                    # Ensure value is in valid range (1-5 for LIDC characteristics)
                    if value > 0:
                        char_vector.append(max(1, min(5, float(value))))
                    else:
                        char_vector.append(0)  # Default value for missing data
                self.characteristics_data.append(char_vector)
            else:
                # For non-nodule cases, append zeros
                self.characteristics_data.append([0] * len(self.characteristic_columns))
    
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        # Get image path and label from dataframe
        row = self.dataframe.iloc[idx]
        img_path = row['image_path']
        label = row['label']
        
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
                if char_predictions.shape[1] > i:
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
                    'nodule_probability': binary_prob[0][1].item(),  # Probability of having nodule
                    'characteristics': {}
                }
                
                # If nodule is detected, predict characteristics
                if binary_pred == 1:
                    char_predictions = char_output[0].cpu().numpy()
                    for i, char_name in enumerate(self.char_names):
                        if i < len(char_predictions):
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
        plt.imshow(image, cmap='gray')
        title = f"CT Scan Image\nPrediction: {'Nodule' if prediction['has_nodule'] else 'No Nodule'}"
        title += f"\nConfidence: {prediction['confidence']:.3f}"
        title += f"\nNodule Probability: {prediction['nodule_probability']:.3f}"
        plt.title(title)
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

def load_and_preprocess_data(csv_path):
    """Load and preprocess the dataset from CSV file"""
    print("Loading dataset from CSV...")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    print(f"Loaded CSV with {len(df)} rows")
    
    # Filter out rows with missing image paths
    df = df.dropna(subset=['image_path'])
    
    # Check if image files exist
    existing_images = []
    for idx, row in df.iterrows():
        if os.path.exists(row['image_path']):
            existing_images.append(idx)
        else:
            print(f"Warning: Image not found: {row['image_path']}")
    
    df = df.loc[existing_images].reset_index(drop=True)
    print(f"Found {len(df)} images with existing files")
    
    # Print dataset statistics
    print(f"Total dataset: {len(df)} images")
    print(f"Positive cases (nodules): {df['label'].sum()}")
    print(f"Negative cases (no nodules): {len(df) - df['label'].sum()}")
    print(f"Nodule percentage: {(df['label'].sum() / len(df)) * 100:.2f}%")
    
    # Show some sample characteristics for nodule cases
    nodule_df = df[df['label'] == 1]
    if len(nodule_df) > 0:
        print(f"\nSample nodule characteristics:")
        char_cols = [col for col in df.columns if '_mean' in col and col.replace('_mean', '') in 
                    ['malignancy', 'calcification', 'subtlety', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture', 'internalStructure']]
        if char_cols:
            print(nodule_df[char_cols].describe())
    
    return df

def create_data_loaders(df, batch_size=32, test_size=0.3, val_size=0.5):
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
    
    # Split data
    train_df, temp_df = train_test_split(df, test_size=test_size, random_state=42, stratify=df['label'])
    val_df, test_df = train_test_split(temp_df, test_size=val_size, random_state=42, stratify=temp_df['label'])
    
    print(f"Train set: {len(train_df)} images ({train_df['label'].sum()} nodules)")
    print(f"Validation set: {len(val_df)} images ({val_df['label'].sum()} nodules)")
    print(f"Test set: {len(test_df)} images ({test_df['label'].sum()} nodules)")
    
    # Create datasets
    train_dataset = LungNoduleDataset(train_df, transform=train_transform, mode='train')
    val_dataset = LungNoduleDataset(val_df, transform=val_test_transform, mode='val')
    test_dataset = LungNoduleDataset(test_df, transform=val_test_transform, mode='test')
    
    # Create data loaders with reduced num_workers for GPU compatibility
    num_workers = 0 if torch.cuda.is_available() else 2  # Use 0 workers for CUDA to avoid issues
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    
    return train_loader, val_loader, test_loader, test_df

def main():
    """Main training and evaluation pipeline"""
    
    # Configuration
    CSV_PATH = "LIDC_PNG_LABELED/lidc_labeled_complete.csv"  # Updated to match new processor output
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
    df = load_and_preprocess_data(CSV_PATH)
    
    # Create data loaders
    train_loader, val_loader, test_loader, test_df = create_data_loaders(df, BATCH_SIZE)
    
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
    sample_indices = np.random.choice(len(test_df), min(3, len(test_df)), replace=False)
    
    for idx in sample_indices:
        img_path = test_df.iloc[idx]['image_path']
        true_label = test_df.iloc[idx]['label']
        
        if os.path.exists(img_path):
            print(f"\nProcessing: {img_path}")
            print(f"True label: {'Nodule' if true_label == 1 else 'No Nodule'}")
            
            prediction = inference.predict(img_path)
            if prediction:
                print(f"Predicted: {'Nodule' if prediction['has_nodule'] else 'No Nodule'}")
                print(f"Confidence: {prediction['confidence']:.3f}")
                print(f"Nodule Probability: {prediction['nodule_probability']:.3f}")
                
                if prediction['has_nodule']:
                    print("Predicted Characteristics:")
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