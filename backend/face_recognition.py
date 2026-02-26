"""
Face recognition service for the Alzheimer's Companion Face Recognition API
"""
import io
import logging
from typing import List, Dict, Any
import cv2
import numpy as np
from PIL import Image
from fastapi import HTTPException
from deepface import DeepFace
from config import FACE_RECOGNITION_MODEL, DETECTOR_BACKEND

logger = logging.getLogger(__name__)


class FaceRecognitionService:
    def __init__(self):
        self.model_name = FACE_RECOGNITION_MODEL
        self.detector_backend = DETECTOR_BACKEND
    
    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """Preprocess uploaded image"""
        try:
            # Convert bytes to PIL Image
            pil_image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if necessary
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Convert to OpenCV format
            opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            return opencv_image
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise HTTPException(status_code=400, detail="Invalid image format")
    
    def detect_and_extract_faces(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect faces and extract regions"""
        try:
            # Use DeepFace to detect faces
            face_objects = DeepFace.extract_faces(
                img_path=image,
                detector_backend=self.detector_backend,
                enforce_detection=False,
                align=True
            )
            
            if not face_objects:
                return []
            
            faces = []
            for i, face_obj in enumerate(face_objects):
                # Handle different return types from DeepFace
                if isinstance(face_obj, dict):
                    # If it's a dict, extract the face array
                    face_array = face_obj.get('face', face_obj)
                    if isinstance(face_array, dict):
                        continue  # Skip if still a dict
                else:
                    face_array = face_obj
                
                # Ensure it's a numpy array and convert to proper format
                if isinstance(face_array, np.ndarray):
                    # Normalize to 0-255 range if needed
                    if face_array.max() <= 1.0:
                        face_array = (face_array * 255).astype(np.uint8)
                    else:
                        face_array = face_array.astype(np.uint8)
                    
                    faces.append({
                        "face_id": i,
                        "face_array": face_array,
                        "confidence": 1.0  # DeepFace doesn't return confidence for extraction
                    })
            
            return faces
            
        except Exception as e:
            logger.error(f"Error detecting faces: {e}")
            return []
    
    def generate_embedding(self, face_array: np.ndarray) -> List[float]:
        """Generate face embedding using DeepFace"""
        try:
            # Generate embedding
            embedding = DeepFace.represent(
                img_path=face_array,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            if embedding and len(embedding) > 0:
                return embedding[0]["embedding"]
            else:
                raise ValueError("No embedding generated")
                
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise HTTPException(status_code=400, detail="Failed to generate face embedding")
