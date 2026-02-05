import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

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

class LungNoduleInference:
    """Inference pipeline for lung nodule classification - Exact match to training"""
    
    def __init__(self, model_path, device='cpu'):
        self.device = torch.device(device)
        print(f"Using device: {self.device}")
        
        # Initialize model with exact same architecture
        self.model = LungNoduleClassifier(num_characteristics=9, pretrained=False)
        
        # Load trained weights
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise e
        
        self.model.to(self.device)
        self.model.eval()
        
        # Define transforms - EXACT SAME as training validation/test transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Characteristic names - EXACT SAME as training
        self.char_names = [
            'malignancy', 'calcification', 'subtlety', 'sphericity', 
            'margin', 'lobulation', 'spiculation', 'texture', 'internalStructure'
        ]
    
    def predict_single_image(self, image_path):
        """Predict nodule presence and characteristics for a single image"""
        try:
            print(f"🔍 Processing: {os.path.basename(image_path)}")
            
            # Load and preprocess image - EXACT SAME as training
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # Forward pass - returns binary_output, char_output
                binary_output, char_output = self.model(image_tensor)
                
                # Get binary prediction (nodule vs no nodule)
                binary_prob = torch.softmax(binary_output, dim=1)
                binary_pred = torch.argmax(binary_output, dim=1).item()
                confidence = binary_prob[0][binary_pred].item()
                
                result = {
                    'image_path': image_path,
                    'has_nodule': bool(binary_pred),
                    'confidence': confidence,
                    'nodule_probability': binary_prob[0][1].item(),  # Probability of having nodule
                    'no_nodule_probability': binary_prob[0][0].item(),  # Probability of no nodule
                    'characteristics': {}
                }
                
                # If nodule is detected, predict characteristics
                if binary_pred == 1:
                    char_predictions = char_output[0].cpu().numpy()
                    for i, char_name in enumerate(self.char_names):
                        # Round to nearest integer and clamp to valid range
                        if char_name == 'internalStructure':
                            # Internal structure is 1-4 range
                            char_value = max(1, min(4, round(char_predictions[i])))
                        elif char_name == 'calcification':
                            # Calcification is 1-6 range
                            char_value = max(1, min(6, round(char_predictions[i])))
                        else:
                            # Most characteristics are 1-5 range
                            char_value = max(1, min(5, round(char_predictions[i])))
                        
                        result['characteristics'][char_name] = char_value
                
                return result
                
        except Exception as e:
            print(f"❌ Error during inference: {e}")
            return None
    
    def predict_batch_images(self, image_paths):
        """Predict on multiple images"""
        results = []
        print(f"🔄 Processing {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths, 1):
            print(f"Progress: {i}/{len(image_paths)}")
            
            if not os.path.exists(image_path):
                print(f"⚠️  Image not found: {image_path}")
                continue
            
            result = self.predict_single_image(image_path)
            if result:
                results.append(result)
        
        return results
    
    def visualize_prediction(self, result):
        """Visualize prediction results - Enhanced version"""
        if not result:
            print("❌ No result to visualize")
            return
        
        try:
            image = Image.open(result['image_path'])
            
            # Create figure with subplots
            fig = plt.figure(figsize=(16, 8))
            
            # Display image
            ax1 = plt.subplot(1, 3, 1)
            plt.imshow(image, cmap='gray' if image.mode == 'L' else None)
            
            # Create title with prediction info
            title = f"CT Scan: {os.path.basename(result['image_path'])}\n"
            title += f"Prediction: {'🔴 NODULE DETECTED' if result['has_nodule'] else '🟢 NO NODULE'}\n"
            title += f"Confidence: {result['confidence']:.1%}"
            
            plt.title(title, fontsize=12, fontweight='bold')
            plt.axis('off')
            
            # Display probability bars
            ax2 = plt.subplot(1, 3, 2)
            probs = [result['no_nodule_probability'], result['nodule_probability']]
            labels = ['No Nodule', 'Nodule']
            colors = ['green', 'red']
            
            bars = plt.bar(labels, probs, color=colors, alpha=0.7)
            plt.title('Classification Probabilities', fontsize=12, fontweight='bold')
            plt.ylabel('Probability')
            plt.ylim(0, 1)
            
            # Add probability values on bars
            for bar, prob in zip(bars, probs):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{prob:.1%}', ha='center', va='bottom', fontweight='bold')
            
            # Display characteristics (if nodule detected)
            ax3 = plt.subplot(1, 3, 3)
            if result['has_nodule'] and result['characteristics']:
                char_names = list(result['characteristics'].keys())
                char_values = list(result['characteristics'].values())
                
                # Create horizontal bar chart
                y_pos = np.arange(len(char_names))
                bars = plt.barh(y_pos, char_values, color='skyblue', alpha=0.7)
                
                plt.yticks(y_pos, char_names)
                plt.xlabel('Predicted Score')
                plt.title('Nodule Characteristics', fontsize=12, fontweight='bold')
                plt.xlim(0, 6)  # Max possible score is 6 for calcification
                
                # Add value labels on bars
                for bar, value in zip(bars, char_values):
                    plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                            str(value), va='center', fontweight='bold')
                
                # Add grid for easier reading
                plt.grid(axis='x', alpha=0.3)
                
            else:
                plt.text(0.5, 0.5, 'No nodule detected\n\nNo characteristics\nto display', 
                        ha='center', va='center', transform=ax3.transAxes, 
                        fontsize=14, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
                plt.axis('off')
            
            plt.tight_layout()
            
            # Save the figure
            save_name = f'prediction_{os.path.basename(result["image_path"]).split(".")[0]}.png'
            plt.savefig(save_name, dpi=300, bbox_inches='tight')
            print(f"💾 Visualization saved as: {save_name}")
            plt.show()
            
        except Exception as e:
            print(f"❌ Error creating visualization: {e}")
    
    def print_detailed_results(self, result):
        """Print detailed text results"""
        if not result:
            return
        
        print("\n" + "="*60)
        print(f"🏥 LUNG NODULE ANALYSIS RESULTS")
        print("="*60)
        print(f"📁 Image: {os.path.basename(result['image_path'])}")
        print(f"🎯 Nodule Detection: {'POSITIVE ✅' if result['has_nodule'] else 'NEGATIVE ❌'}")
        print(f"📊 Confidence: {result['confidence']:.1%}")
        print(f"📈 Nodule Probability: {result['nodule_probability']:.1%}")
        print(f"📉 No Nodule Probability: {result['no_nodule_probability']:.1%}")
        
        if result['has_nodule'] and result['characteristics']:
            print(f"\n🔬 NODULE CHARACTERISTICS:")
            print("-" * 40)
            
            # Define characteristic interpretations
            interpretations = {
                'malignancy': {1: 'Highly Unlikely', 2: 'Moderately Unlikely', 3: 'Indeterminate', 4: 'Moderately Suspicious', 5: 'Highly Suspicious'},
                'subtlety': {1: 'Extremely Subtle', 2: 'Moderately Subtle', 3: 'Fairly Subtle', 4: 'Moderately Obvious', 5: 'Obvious'},
                'sphericity': {1: 'Linear', 2: 'Ovoid/Linear', 3: 'Ovoid', 4: 'Ovoid/Round', 5: 'Round'},
                'margin': {1: 'Poorly Defined', 2: 'Near Poorly Defined', 3: 'Lobulated', 4: 'Near Sharp', 5: 'Sharp'},
                'lobulation': {1: 'No Lobulation', 2: 'Nearly No Lobulation', 3: 'Medium Lobulation', 4: 'Near Marked Lobulation', 5: 'Marked Lobulation'},
                'spiculation': {1: 'No Spiculation', 2: 'Nearly No Spiculation', 3: 'Medium Spiculation', 4: 'Near Marked Spiculation', 5: 'Marked Spiculation'},
                'calcification': {1: 'Popcorn', 2: 'Laminated', 3: 'Solid', 4: 'Non-central', 5: 'Central', 6: 'Absent'},
                'internalStructure': {1: 'Soft Tissue', 2: 'Fluid', 3: 'Fat', 4: 'Air'},
                'texture': {1: 'Non-Solid/GGO', 2: 'Non-Solid/Mixed', 3: 'Part-Solid/Mixed', 4: 'Solid/Mixed', 5: 'Solid'}
            }
            
            for char_name, char_value in result['characteristics'].items():
                interpretation = interpretations.get(char_name, {}).get(char_value, 'Unknown')
                print(f"  {char_name.capitalize():15} : {char_value} ({interpretation})")
        
        print("\n" + "="*60)

def main():
    """Main inference function"""
    print("🫁 LUNG NODULE CLASSIFIER - INFERENCE MODE")
    print("=" * 50)
    
    # Configuration
    MODEL_PATH = 'best_lung_nodule_model.pth'
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found: {MODEL_PATH}")
        print("Please make sure the .pth file is in the same directory as this script.")
        return
    
    # Initialize device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Initialize inference pipeline
    try:
        inference = LungNoduleInference(MODEL_PATH, device)
    except Exception as e:
        print(f"❌ Failed to initialize inference pipeline: {e}")
        return
    
    while True:
        print("\n🔥 Choose an option:")
        print("1. Predict on single image")
        print("2. Predict on multiple images (batch)")
        print("3. Predict on folder of images")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            # Single image prediction
            image_path = input("\n📁 Enter image path: ").strip().strip('"')
            
            if not os.path.exists(image_path):
                print(f"❌ Image not found: {image_path}")
                continue
            
            result = inference.predict_single_image(image_path)
            if result:
                inference.print_detailed_results(result)
                
                if input("\n🖼️  Show visualization? (y/n): ").lower() == 'y':
                    inference.visualize_prediction(result)
        
        elif choice == '2':
            # Multiple images prediction
            print("\n📁 Enter image paths (one per line, empty line to finish):")
            image_paths = []
            while True:
                path = input().strip().strip('"')
                if not path:
                    break
                image_paths.append(path)
            
            if image_paths:
                results = inference.predict_batch_images(image_paths)
                
                print(f"\n📊 BATCH RESULTS SUMMARY:")
                print("-" * 50)
                
                nodule_count = 0
                for result in results:
                    if result['has_nodule']:
                        nodule_count += 1
                    print(f"📄 {os.path.basename(result['image_path'])}: {'NODULE' if result['has_nodule'] else 'NO NODULE'} ({result['confidence']:.1%})")
                
                print(f"\n📈 Summary: {nodule_count}/{len(results)} images contain nodules")
                
                if input("\n🖼️  Show detailed results for each image? (y/n): ").lower() == 'y':
                    for result in results:
                        inference.print_detailed_results(result)
                        if input("Show visualization for this image? (y/n): ").lower() == 'y':
                            inference.visualize_prediction(result)
        
        elif choice == '3':
            # Folder prediction
            folder_path = input("\n📁 Enter folder path: ").strip().strip('"')
            
            if not os.path.exists(folder_path):
                print(f"❌ Folder not found: {folder_path}")
                continue
            
            # Get all image files
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.dcm']
            image_paths = []
            
            for file in os.listdir(folder_path):
                if any(file.lower().endswith(ext) for ext in extensions):
                    image_paths.append(os.path.join(folder_path, file))
            
            if not image_paths:
                print("❌ No image files found in the folder")
                continue
            
            print(f"📁 Found {len(image_paths)} images")
            results = inference.predict_batch_images(image_paths)
            
            # Print summary
            print(f"\n📊 FOLDER ANALYSIS COMPLETE:")
            print("-" * 50)
            
            nodule_count = 0
            for result in results:
                if result['has_nodule']:
                    nodule_count += 1
                print(f"📄 {os.path.basename(result['image_path'])}: {'🔴 NODULE' if result['has_nodule'] else '🟢 CLEAR'} ({result['confidence']:.1%})")
            
            print(f"\n📈 Final Summary: {nodule_count}/{len(results)} images contain nodules ({nodule_count/len(results)*100:.1f}%)")
        
        elif choice == '4':
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()