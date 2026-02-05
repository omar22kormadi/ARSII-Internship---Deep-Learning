#!/usr/bin/env python3
"""
FastAPI server for lung nodule classification
Provides REST API endpoints for the React frontend

python api.py
# Server runs at http://localhost:8000
# API docs at http://localhost:8000/docs


"""

import os
import io
import sys
import uuid
import traceback
from typing import Optional, Dict, Any
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from pydantic import BaseModel

# Import the model class (same as in test script)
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

# Response models
class CharacteristicResponse(BaseModel):
    value: int
    name: str
    description: str
    risk_level: str

class PredictionResponse(BaseModel):
    success: bool
    has_nodule: bool
    confidence: float
    nodule_probability: float
    no_nodule_probability: float
    characteristics: Dict[str, CharacteristicResponse]
    message: str
    analysis_id: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    version: str

# Global model instance
model_instance = None
device = None
transform = None

# Characteristic information
CHAR_INFO = {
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

def get_risk_level(char_key: str, value: int) -> str:
    """Get risk level based on characteristic and value"""
    if char_key == 'malignancy':
        if value >= 4:
            return "HIGH RISK"
        elif value >= 3:
            return "MODERATE RISK"
        else:
            return "LOW RISK"
    else:
        if value >= 4:
            return "High"
        elif value >= 3:
            return "Moderate"
        else:
            return "Low"

def load_model(model_path: str = "final_lung_nodule_model.pth"):
    """Load the trained model"""
    global model_instance, device, transform
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading model on device: {device}")
        
        # Initialize model
        model_instance = LungNoduleClassifier(num_characteristics=9, pretrained=False)
        
        # Load state dict
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        state_dict = torch.load(model_path, map_location=device)
        model_instance.load_state_dict(state_dict)
        model_instance.to(device)
        model_instance.eval()
        
        # Define transform
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print("Model loaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error loading model: {e}")
        traceback.print_exc()
        return False

def predict_image(image: Image.Image) -> Dict[str, Any]:
    """Make prediction on PIL Image"""
    global model_instance, device, transform
    
    if model_instance is None:
        raise ValueError("Model not loaded")
    
    try:
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Transform image
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            binary_output, char_output = model_instance(image_tensor)
            
            # Get binary prediction
            binary_prob = torch.softmax(binary_output, dim=1)
            binary_pred = torch.argmax(binary_output, dim=1).item()
            confidence = binary_prob[0][binary_pred].item()
            nodule_prob = binary_prob[0][1].item()
            no_nodule_prob = binary_prob[0][0].item()
            
            result = {
                'has_nodule': bool(binary_pred),
                'confidence': confidence,
                'nodule_probability': nodule_prob,
                'no_nodule_probability': no_nodule_prob,
                'characteristics': {}
            }
            
            # If nodule is detected, predict characteristics
            if binary_pred == 1:
                char_predictions = char_output[0].cpu().numpy()
                for i, (char_key, char_info) in enumerate(CHAR_INFO.items()):
                    # Clamp values to reasonable range
                    if char_key == 'calcification':
                        char_value = max(1, min(6, round(char_predictions[i])))
                    else:
                        char_value = max(1, min(5, round(char_predictions[i])))
                    
                    result['characteristics'][char_key] = {
                        'value': char_value,
                        'name': char_info['name'],
                        'description': char_info['description'],
                        'risk_level': get_risk_level(char_key, char_value)
                    }
            
            return result
            
    except Exception as e:
        raise ValueError(f"Error during prediction: {str(e)}")

# Initialize FastAPI app
app = FastAPI(
    title="Lung Nodule Classifier API",
    description="REST API for lung nodule detection and analysis",
    version="1.0.0"
)

# Add CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    success = load_model()
    if not success:
        print("WARNING: Failed to load model on startup")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=model_instance is not None,
        device=str(device) if device else "unknown",
        version="1.0.0"
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_nodule(file: UploadFile = File(...)):
    """
    Analyze CT scan image for lung nodules
    
    - **file**: CT scan image file (JPEG, PNG, etc.)
    
    Returns prediction results including nodule detection and characteristics
    """
    
    if model_instance is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please check server logs."
        )
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file."
        )
    
    # Generate analysis ID
    analysis_id = str(uuid.uuid4())
    
    try:
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Make prediction
        prediction = predict_image(image)
        
        # Format characteristics for response
        formatted_characteristics = {}
        for char_key, char_data in prediction['characteristics'].items():
            formatted_characteristics[char_key] = CharacteristicResponse(**char_data)
        
        # Create response
        response = PredictionResponse(
            success=True,
            has_nodule=prediction['has_nodule'],
            confidence=prediction['confidence'],
            nodule_probability=prediction['nodule_probability'],
            no_nodule_probability=prediction['no_nodule_probability'],
            characteristics=formatted_characteristics,
            message="Analysis completed successfully" if prediction['has_nodule'] 
                   else "No nodule detected in the scan",
            analysis_id=analysis_id
        )
        
        return response
        
    except Exception as e:
        print(f"Error in prediction: {e}")
        traceback.print_exc()
        
        # Return error response
        return PredictionResponse(
            success=False,
            has_nodule=False,
            confidence=0.0,
            nodule_probability=0.0,
            no_nodule_probability=0.0,
            characteristics={},
            message=f"Error during analysis: {str(e)}",
            analysis_id=analysis_id
        )

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Lung Nodule Classifier API",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health - Check API health",
            "predict": "POST /predict - Analyze CT scan image",
            "docs": "GET /docs - API documentation"
        },
        "model_loaded": model_instance is not None,
        "device": str(device) if device else "unknown"
    }

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle unexpected exceptions"""
    print(f"Unexpected error: {exc}")
    traceback.print_exc()
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "Internal server error occurred",
            "detail": str(exc)
        }
    )

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Lung Nodule Classifier API server')
    parser.add_argument('--host', default='0.0.0.0', help='Host address (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8000, help='Port number (default: 8000)')
    parser.add_argument('--model', default='final_lung_nodule_model.pth', 
                       help='Path to model file (default: final_lung_nodule_model.pth)')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload for development')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Make sure you have trained the model and the .pth file is available")
        sys.exit(1)
    
    print(f"Starting Lung Nodule Classifier API server...")
    print(f"Model: {args.model}")
    print(f"Server will be available at: http://{args.host}:{args.port}")
    print(f"API Documentation: http://{args.host}:{args.port}/docs")
    
    # Run server
    uvicorn.run(
        "api:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )