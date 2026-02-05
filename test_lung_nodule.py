#!/usr/bin/env python3
"""
Standalone test script for lung nodule classifier
Usage: python test_lung_nodule.py <image_path>
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models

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

class LungNodulePredictor:
    """Enhanced inference pipeline for lung nodule classification"""
    
    def __init__(self, model_path, device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = LungNoduleClassifier(num_characteristics=9, pretrained=False)
        
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
            
        self.model.to(self.device)
        self.model.eval()
        
        # Define transforms for inference
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Characteristic names and their interpretations
        self.char_info = {
            'malignancy': {
                'name': 'Malignancy',
                'description': 'Likelihood of cancer (1=benign, 5=malignant)'
            },
            'calcification': {
                'name': 'Calcification',
                'description': 'Presence of calcium deposits (1=none, 6=extensive)'
            },
            'subtlety': {
                'name': 'Subtlety',
                'description': 'How obvious the nodule is (1=subtle, 5=obvious)'
            },
            'sphericity': {
                'name': 'Sphericity',
                'description': 'How round the nodule is (1=linear, 5=round)'
            },
            'margin': {
                'name': 'Margin',
                'description': 'Edge definition (1=poorly defined, 5=sharp)'
            },
            'lobulation': {
                'name': 'Lobulation',
                'description': 'Presence of lobes (1=none, 5=marked)'
            },
            'spiculation': {
                'name': 'Spiculation',
                'description': 'Spiky projections (1=none, 5=marked)'
            },
            'texture': {
                'name': 'Texture',
                'description': 'Internal texture (1=non-solid, 5=solid)'
            },
            'internalStructure': {
                'name': 'Internal Structure',
                'description': 'Internal composition (1=soft tissue, 4=fat)'
            }
        }
    
    def predict(self, image_path):
        """Predict nodule presence and characteristics for a single image"""
        try:
            # Load and validate image
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
                
            # Load and preprocess image
            try:
                image = Image.open(image_path).convert('RGB')
                print(f"Loaded image: {image.size}")
            except Exception as e:
                raise ValueError(f"Error loading image: {e}")
            
            # Transform image
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                binary_output, char_output = self.model(image_tensor)
                
                # Get binary prediction
                binary_prob = torch.softmax(binary_output, dim=1)
                binary_pred = torch.argmax(binary_output, dim=1).item()
                confidence = binary_prob[0][binary_pred].item()
                nodule_prob = binary_prob[0][1].item()  # Probability of nodule
                
                result = {
                    'has_nodule': bool(binary_pred),
                    'confidence': confidence,
                    'nodule_probability': nodule_prob,
                    'no_nodule_probability': binary_prob[0][0].item(),
                    'characteristics': {}
                }
                
                # If nodule is detected, predict characteristics
                if binary_pred == 1:
                    char_predictions = char_output[0].cpu().numpy()
                    for i, (char_key, char_info) in enumerate(self.char_info.items()):
                        # Clamp values to reasonable range
                        if char_key == 'calcification':
                            char_value = max(1, min(6, round(char_predictions[i])))
                        else:
                            char_value = max(1, min(5, round(char_predictions[i])))
                        
                        result['characteristics'][char_key] = {
                            'value': char_value,
                            'name': char_info['name'],
                            'description': char_info['description']
                        }
                
                return result
                
        except Exception as e:
            print(f"Error during inference: {e}")
            return None
    
    def visualize_prediction(self, image_path, prediction, save_path=None):
        """Visualize prediction results with enhanced display"""
        try:
            image = Image.open(image_path)
            
            if prediction['has_nodule']:
                fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            else:
                fig, axes = plt.subplots(1, 1, figsize=(10, 8))
                axes = [axes]
            
            # Display image
            axes[0].imshow(image)
            title = f"CT Scan Analysis\n"
            title += f"Prediction: {'🔴 NODULE DETECTED' if prediction['has_nodule'] else '🟢 NO NODULE'}\n"
            title += f"Confidence: {prediction['confidence']:.1%}\n"
            title += f"Nodule Probability: {prediction['nodule_probability']:.1%}"
            axes[0].set_title(title, fontsize=12, pad=20)
            axes[0].axis('off')
            
            # Display characteristics (if nodule detected)
            if prediction['has_nodule'] and prediction['characteristics'] and len(axes) > 1:
                char_data = prediction['characteristics']
                char_names = [info['name'] for info in char_data.values()]
                char_values = [info['value'] for info in char_data.values()]
                
                # Create color map based on values
                colors = ['#FF6B6B' if v >= 4 else '#4ECDC4' if v >= 3 else '#45B7D1' if v >= 2 else '#96CEB4' for v in char_values]
                
                bars = axes[1].barh(char_names, char_values, color=colors)
                axes[1].set_xlabel('Predicted Score', fontsize=12)
                axes[1].set_title('Nodule Characteristics Analysis', fontsize=14, pad=20)
                axes[1].set_xlim(0, 6)
                axes[1].grid(axis='x', alpha=0.3)
                
                # Add value labels on bars
                for bar, value in zip(bars, char_values):
                    axes[1].text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                                str(value), va='center', fontweight='bold')
                
                # Add color legend
                legend_elements = [
                    plt.Rectangle((0,0),1,1, facecolor='#FF6B6B', label='High (4-5)'),
                    plt.Rectangle((0,0),1,1, facecolor='#4ECDC4', label='Moderate (3)'),
                    plt.Rectangle((0,0),1,1, facecolor='#45B7D1', label='Low (2)'),
                    plt.Rectangle((0,0),1,1, facecolor='#96CEB4', label='Very Low (1)')
                ]
                axes[1].legend(handles=legend_elements, loc='lower right')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Visualization saved to: {save_path}")
            
            plt.show()
            
        except Exception as e:
            print(f"Error creating visualization: {e}")
    
    def print_detailed_results(self, prediction, image_path):
        """Print detailed analysis results"""
        print("\n" + "="*60)
        print("LUNG NODULE ANALYSIS RESULTS")
        print("="*60)
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Analysis Time: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        print("-"*60)
        
        if prediction['has_nodule']:
            print("🔴 NODULE DETECTED")
            print(f"Confidence: {prediction['confidence']:.1%}")
            print(f"Nodule Probability: {prediction['nodule_probability']:.1%}")
            
            if prediction['characteristics']:
                print("\nDETAILED CHARACTERISTICS:")
                print("-"*40)
                for char_key, char_data in prediction['characteristics'].items():
                    value = char_data['value']
                    name = char_data['name']
                    desc = char_data['description']
                    
                    # Risk level based on characteristic
                    if char_key == 'malignancy':
                        risk = "⚠️  HIGH RISK" if value >= 4 else "⚠️  MODERATE RISK" if value >= 3 else "✅ LOW RISK"
                    else:
                        risk = "High" if value >= 4 else "Moderate" if value >= 3 else "Low"
                    
                    print(f"{name:20s}: {value}/5  ({risk})")
                    print(f"{'':20s}  {desc}")
                    print()
        else:
            print("🟢 NO NODULE DETECTED")
            print(f"Confidence: {prediction['confidence']:.1%}")
            print(f"No Nodule Probability: {prediction['no_nodule_probability']:.1%}")
        
        print("="*60)

def main():
    parser = argparse.ArgumentParser(description='Test lung nodule classifier on a new image')
    parser.add_argument('image_path', help='Path to the CT scan image')
    parser.add_argument('--model', default='best_lung_nodule_model.pth', 
                       help='Path to the trained model file (default: best_lung_nodule_model.pth)')
    parser.add_argument('--save-viz', help='Save visualization to this path')
    parser.add_argument('--no-viz', action='store_true', help='Skip visualization')
    
    args = parser.parse_args()
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Make sure you have trained the model and the .pth file is in the current directory")
        return
    
    # Check if image file exists
    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found: {args.image_path}")
        return
    
    # Initialize predictor
    try:
        predictor = LungNodulePredictor(args.model)
    except Exception as e:
        print(f"Error initializing predictor: {e}")
        return
    
    # Make prediction
    print(f"Analyzing image: {args.image_path}")
    prediction = predictor.predict(args.image_path)
    
    if prediction is None:
        print("Failed to make prediction")
        return
    
    # Print detailed results
    predictor.print_detailed_results(prediction, args.image_path)
    
    # Create visualization
    if not args.no_viz:
        save_path = args.save_viz if args.save_viz else f"analysis_{os.path.splitext(os.path.basename(args.image_path))[0]}.png"
        predictor.visualize_prediction(args.image_path, prediction, save_path)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_lung_nodule.py <image_path> [options]")
        print("Example: python test_lung_nodule.py scan.jpg")
        print("Example: python test_lung_nodule.py scan.jpg --model my_model.pth --save-viz result.png")
        sys.exit(1)
    
    main()