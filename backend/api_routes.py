"""
API routes for the Alzheimer's Companion Face Recognition API
"""
import logging
import json
import base64
from datetime import datetime
from typing import Optional
from fastapi import File, UploadFile, HTTPException, Form, Depends
from models import PersonProfile, RecognitionResponse, AddFaceResponse, HealthResponse
from database import DatabaseManager
from face_recognition import FaceRecognitionService
from config import SIMILARITY_THRESHOLD, API_VERSION

logger = logging.getLogger(__name__)


class APIRoutes:
    def __init__(self, db_manager: DatabaseManager, face_service: FaceRecognitionService):
        self.db_manager = db_manager
        self.face_service = face_service
    
    async def health_check(self) -> HealthResponse:
        """Health check endpoint"""
        return HealthResponse(
            status="healthy",
            timestamp=datetime.utcnow(),
            version=API_VERSION
        )
    
    async def recognize_face(
        self,
        file: UploadFile = File(..., description="Image file containing face to recognize")
    ) -> RecognitionResponse:
        """
        Recognize a face from uploaded image
        """
        try:
            # Validate file type
            if not file.content_type or not file.content_type.startswith('image/'):
                raise HTTPException(status_code=400, detail="File must be an image")
            
            # Read image
            image_bytes = await file.read()
            if len(image_bytes) == 0:
                raise HTTPException(status_code=400, detail="Empty file")
            
            # Preprocess image
            image = self.face_service.preprocess_image(image_bytes)
            
            # Detect faces
            faces = self.face_service.detect_and_extract_faces(image)
            
            if not faces:
                return RecognitionResponse(
                    recognized=False,
                    message="No face detected in the image"
                )
            
            # Use the first detected face for recognition
            primary_face = faces[0]
            
            # Generate embedding
            embedding = self.face_service.generate_embedding(primary_face["face_array"])
            
            # Search for matching face in database
            match = await self.db_manager.find_matching_face(embedding, SIMILARITY_THRESHOLD)
            
            if match:
                return RecognitionResponse(
                    recognized=True,
                    confidence=match["confidence"],
                    person_id=match["person_id"],
                    name=match["name"],
                    relation=match["relation"],
                    memory_cues=match["memory_cues"],
                    notes=match["notes"],
                    message=f"Recognized {match['name']} with {match['confidence']:.2%} confidence"
                )
            else:
                return RecognitionResponse(
                    recognized=False,
                    message="Face not found in database"
                )
                
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in recognize_face: {e}")
            raise HTTPException(status_code=500, detail="Internal server error during recognition")
    
    async def add_face(
        self,
        file: UploadFile = File(..., description="Image file containing face to add"),
        name: str = Form(..., description="Person's name"),
        relation: str = Form(..., description="Relationship to patient"),
        memory_cues: str = Form(default="[]", description="JSON array of memory cues"),
        notes: Optional[str] = Form(None, description="Additional notes")
    ) -> AddFaceResponse:
        """
        Add a new face to the database
        """
        print(f"[ADD_FACE] Starting add_face for: {name}, relation: {relation}")
        try:
            # Validate file type
            if not file.content_type or not file.content_type.startswith('image/'):
                raise HTTPException(status_code=400, detail="File must be an image")
            
            # Read image
            image_bytes = await file.read()
            if len(image_bytes) == 0:
                raise HTTPException(status_code=400, detail="Empty file")
            
            # Parse memory cues
            print(f"[ADD_FACE] Parsing memory cues: {memory_cues}")
            try:
                memory_cues_list = json.loads(memory_cues) if memory_cues != "[]" else []
                if not isinstance(memory_cues_list, list):
                    raise ValueError("Memory cues must be a list")
                print(f"[ADD_FACE] Parsed memory cues: {memory_cues_list}")
            except json.JSONDecodeError:
                print(f"[ADD_FACE] Failed to parse memory cues: {memory_cues}")
                raise HTTPException(status_code=400, detail="Invalid memory_cues format. Must be valid JSON array")
            
            # Create profile object
            print(f"[ADD_FACE] Creating profile for {name}")
            profile = PersonProfile(
                name=name,
                relation=relation,
                memory_cues=memory_cues_list,
                notes=notes
            )
            print(f"[ADD_FACE] Profile created successfully")
            
            # Preprocess image
            image = self.face_service.preprocess_image(image_bytes)
            
            # Detect faces
            faces = self.face_service.detect_and_extract_faces(image)
            
            if not faces:
                print(f"[ADD_FACE] No faces detected in image")
                return AddFaceResponse(
                    success=False,
                    message="No face detected in the image"
                )
            
            if len(faces) > 1:
                print(f"[ADD_FACE] Multiple faces detected ({len(faces)}), using the first one")
                logger.warning(f"Multiple faces detected ({len(faces)}), using the first one")
            
            # Use the first detected face
            primary_face = faces[0]
            print(f"[ADD_FACE] Using primary face with confidence: {primary_face.get('confidence', 'N/A')}")
            
            # Generate embedding
            print(f"[ADD_FACE] Generating face embedding...")
            embedding = self.face_service.generate_embedding(primary_face["face_array"])
            print(f"[ADD_FACE] Embedding generated, dimension: {len(embedding)}")
            
            # Convert image to base64 for storage
            print(f"[ADD_FACE] Converting image to base64 for storage...")
            image_base64 = base64.b64encode(image_bytes).decode('utf-8')
            print(f"[ADD_FACE] Base64 conversion complete, length: {len(image_base64)}")
            
            # Store in database
            print(f"[ADD_FACE] Storing profile and embedding in database...")
            person_id = await self.db_manager.store_face_profile(profile, embedding, image_base64)
            print(f"[ADD_FACE] Successfully stored with person_id: {person_id}")
            
            print(f"[ADD_FACE] Operation completed successfully for {name}")
            return AddFaceResponse(
                success=True,
                person_id=person_id,
                message=f"Successfully added {name} to the database"
            )
            
        except HTTPException:
            raise
        except Exception as e:
            print(f"[ADD_FACE] ERROR: {str(e)}")
            logger.error(f"Error in add_face: {e}")
            raise HTTPException(status_code=500, detail="Internal server error while adding face")
    
    async def list_profiles(self):
        """
        List all stored profiles (for management purposes)
        """
        try:
            result = self.db_manager.supabase.table(self.db_manager.faces_table).select("id,name,relation,created_at").execute()
            return {"profiles": result.data}
            
        except Exception as e:
            logger.error(f"Error listing profiles: {e}")
            raise HTTPException(status_code=500, detail="Error retrieving profiles")
    
    async def delete_profile(self, person_id: str):
        """
        Delete a profile and its associated embeddings
        """
        try:
            # Delete embeddings first
            self.db_manager.supabase.table(self.db_manager.embeddings_table).delete().eq("person_id", person_id).execute()
            
            # Delete profile
            result = self.db_manager.supabase.table(self.db_manager.faces_table).delete().eq("id", person_id).execute()
            
            if result.data:
                return {"message": f"Profile {person_id} deleted successfully"}
            else:
                raise HTTPException(status_code=404, detail="Profile not found")
                
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error deleting profile: {e}")
            raise HTTPException(status_code=500, detail="Error deleting profile")
