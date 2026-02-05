import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from collections import Counter
import cv2

# Import your model class
class LungNoduleClassifier(nn.Module):
    def __init__(self, num_characteristics=9, pretrained=True):
        super(LungNoduleClassifier, self).__init__()
        self.backbone = models.resnet50(pretrained=pretrained)
        self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])
        num_features = self.backbone.fc.in_features
        
        self.binary_classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )
        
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
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        binary_output = self.binary_classifier(features)
        characteristics_output = self.characteristics_predictor(features)
        return binary_output, characteristics_output

def analyze_dataset(csv_path):
    """Analyze the dataset for potential issues"""
    print("="*60)
    print("DATASET ANALYSIS")
    print("="*60)
    
    if not os.path.exists(csv_path):
        print(f"❌ CSV file not found: {csv_path}")
        return None
    
    df = pd.read_csv(csv_path)
    print(f"📊 Total images in CSV: {len(df)}")
    
    # Check label distribution
    label_counts = df['label'].value_counts()
    print(f"\n📈 Label Distribution:")
    print(f"   Label 0 (No Nodule): {label_counts.get(0, 0)} ({label_counts.get(0, 0)/len(df)*100:.1f}%)")
    print(f"   Label 1 (Nodule): {label_counts.get(1, 0)} ({label_counts.get(1, 0)/len(df)*100:.1f}%)")
    
    # Check for class imbalance
    if label_counts.get(1, 0) / len(df) < 0.1:
        print("⚠️  WARNING: Severe class imbalance! Less than 10% positive cases")
    elif label_counts.get(1, 0) / len(df) < 0.2:
        print("⚠️  WARNING: Class imbalance! Less than 20% positive cases")
    
    # Check image file existence
    existing_images = 0
    missing_images = []
    for idx, row in df.iterrows():
        if os.path.exists(row['image_path']):
            existing_images += 1
        else:
            missing_images.append(row['image_path'])
    
    print(f"\n📁 Image Files:")
    print(f"   Existing: {existing_images}/{len(df)} ({existing_images/len(df)*100:.1f}%)")
    if missing_images:
        print(f"   Missing: {len(missing_images)}")
        print("   First few missing files:")
        for img in missing_images[:5]:
            print(f"     - {img}")
    
    # Analyze nodule characteristics
    nodule_df = df[df['label'] == 1]
    if len(nodule_df) > 0:
        print(f"\n🔬 Nodule Characteristics Analysis:")
        char_cols = [col for col in df.columns if '_mean' in col]
        if char_cols:
            print(f"   Found {len(char_cols)} characteristic columns")
            for col in char_cols[:5]:  # Show first 5
                non_null = nodule_df[col].notna().sum()
                print(f"   {col}: {non_null}/{len(nodule_df)} non-null values")
        else:
            print("   ❌ No characteristic columns found!")
    
    return df

def analyze_sample_images(df, num_samples=5):
    """Analyze sample images from each class"""
    print("\n" + "="*60)
    print("SAMPLE IMAGE ANALYSIS")
    print("="*60)
    
    # Sample images from each class
    label_0_samples = df[df['label'] == 0].sample(min(num_samples, len(df[df['label'] == 0])))
    label_1_samples = df[df['label'] == 1].sample(min(num_samples, len(df[df['label'] == 1])))
    
    def analyze_image_stats(img_path, label):
        try:
            img = Image.open(img_path)
            img_array = np.array(img)
            
            print(f"   📸 {os.path.basename(img_path)} (Label: {label})")
            print(f"      Size: {img.size}, Mode: {img.mode}")
            print(f"      Pixel range: [{img_array.min()}, {img_array.max()}]")
            print(f"      Mean: {img_array.mean():.2f}, Std: {img_array.std():.2f}")
            
            # Check if image is too dark/bright
            if img_array.mean() < 50:
                print("      ⚠️  Image seems very dark")
            elif img_array.mean() > 200:
                print("      ⚠️  Image seems very bright")
            
            return True
        except Exception as e:
            print(f"   ❌ Error loading {img_path}: {e}")
            return False
    
    print("\n🔍 Label 0 (No Nodule) Samples:")
    for _, row in label_0_samples.iterrows():
        analyze_image_stats(row['image_path'], 0)
    
    print("\n🔍 Label 1 (Nodule) Samples:")
    for _, row in label_1_samples.iterrows():
        analyze_image_stats(row['image_path'], 1)

def test_model_predictions(model_path, df, num_test=10):
    """Test model predictions on sample images"""
    print("\n" + "="*60)
    print("MODEL PREDICTION ANALYSIS")
    print("="*60)
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")
    
    try:
        model = LungNoduleClassifier(num_characteristics=9, pretrained=False)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Define transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Test on samples from each class
    print("\n🧪 Testing Predictions:")
    
    for label in [0, 1]:
        label_df = df[df['label'] == label]
        if len(label_df) == 0:
            continue
            
        samples = label_df.sample(min(num_test//2, len(label_df)))
        print(f"\n   Label {label} ({'No Nodule' if label == 0 else 'Nodule'}) samples:")
        
        predictions = []
        confidences = []
        
        for _, row in samples.iterrows():
            try:
                img_path = row['image_path']
                if not os.path.exists(img_path):
                    continue
                
                # Load and preprocess image
                image = Image.open(img_path).convert('RGB')
                image_tensor = transform(image).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    binary_output, _ = model(image_tensor)
                    probs = torch.softmax(binary_output, dim=1)
                    pred = torch.argmax(binary_output, dim=1).item()
                    conf = probs[0][pred].item()
                    nodule_prob = probs[0][1].item()
                
                predictions.append(pred)
                confidences.append(conf)
                
                print(f"      {os.path.basename(img_path)}: Pred={pred}, Conf={conf:.3f}, NoduleProb={nodule_prob:.3f}")
                
            except Exception as e:
                print(f"      ❌ Error with {img_path}: {e}")
        
        if predictions:
            correct = sum(1 for p in predictions if p == label)
            print(f"   📊 Accuracy for label {label}: {correct}/{len(predictions)} ({correct/len(predictions)*100:.1f}%)")
            print(f"   📊 Average confidence: {np.mean(confidences):.3f}")

def check_preprocessing_pipeline(sample_image_path):
    """Check if preprocessing matches training"""
    print("\n" + "="*60)
    print("PREPROCESSING PIPELINE CHECK")
    print("="*60)
    
    if not os.path.exists(sample_image_path):
        print(f"❌ Sample image not found: {sample_image_path}")
        return
    
    try:
        # Load original image
        original = Image.open(sample_image_path)
        print(f"📸 Original image: {original.size}, mode: {original.mode}")
        
        # Apply transforms step by step
        print("\n🔄 Applying transforms:")
        
        # Step 1: Convert to RGB
        rgb_img = original.convert('RGB')
        print(f"   1. RGB conversion: {rgb_img.size}")
        
        # Step 2: Resize
        resized = rgb_img.resize((224, 224))
        print(f"   2. Resize to 224x224: {resized.size}")
        
        # Step 3: To tensor
        tensor_transform = transforms.ToTensor()
        tensor_img = tensor_transform(resized)
        print(f"   3. To tensor: {tensor_img.shape}, range: [{tensor_img.min():.3f}, {tensor_img.max():.3f}]")
        
        # Step 4: Normalize
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        normalized = normalize(tensor_img)
        print(f"   4. Normalized: range: [{normalized.min():.3f}, {normalized.max():.3f}]")
        
        # Check for unusual values
        if torch.isnan(normalized).any():
            print("   ⚠️  WARNING: NaN values found after normalization!")
        if torch.isinf(normalized).any():
            print("   ⚠️  WARNING: Infinite values found after normalization!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in preprocessing check: {e}")
        return False

def main():
    """Main debugging function"""
    print("🔍 LUNG NODULE CLASSIFIER DEBUGGING TOOL")
    print("This will help identify issues with your model and dataset")
    
    # Configuration
    CSV_PATH = "LIDC_PNG_LABELED/lidc_labeled_complete.csv"
    MODEL_PATH = "final_lung_nodule_model.pth"
    
    # 1. Analyze dataset
    df = analyze_dataset(CSV_PATH)
    
    if df is not None:
        # 2. Analyze sample images
        analyze_sample_images(df, num_samples=3)
        
        # 3. Test model predictions
        test_model_predictions(MODEL_PATH, df, num_test=10)
        
        # 4. Check preprocessing on a sample image
        sample_images = df[df['label'] == 1]['image_path'].tolist()
        if sample_images:
            check_preprocessing_pipeline(sample_images[0])
    
    print("\n" + "="*60)
    print("DEBUGGING COMPLETE")
    print("="*60)
    print("\n💡 NEXT STEPS:")
    print("1. Check the output above for any warnings or errors")
    print("2. If class imbalance is severe, consider data augmentation")
    print("3. If preprocessing looks wrong, fix the transforms")
    print("4. If model predictions are all wrong, retrain with better data")
    print("5. Share the output with me for specific recommendations!")

if __name__ == "__main__":
    main()