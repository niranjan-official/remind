"""
Database operations for the Alzheimer's Companion Face Recognition API
"""
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime
import numpy as np
from fastapi import HTTPException
from supabase import Client
from models import PersonProfile
from config import FACES_TABLE, EMBEDDINGS_TABLE

logger = logging.getLogger(__name__)


class DatabaseManager:
    def __init__(self, supabase_client: Client):
        self.supabase = supabase_client
        self.faces_table = FACES_TABLE
        self.embeddings_table = EMBEDDINGS_TABLE
    
    async def create_tables_if_not_exist(self):
        """Create tables if they don't exist"""
        try:
            # This would typically be handled through Supabase dashboard or migrations
            # For now, we'll assume tables exist
            pass
        except Exception as e:
            logger.error(f"Error creating tables: {e}")
            raise HTTPException(status_code=500, detail="Database setup error")
    
    async def store_face_profile(self, profile: PersonProfile, embedding: List[float], 
                                image_data: str) -> str:
        """Store face profile and embedding in database"""
        try:
            # Insert face profile
            profile_data = {
                "name": profile.name,
                "relation": profile.relation,
                "memory_cues": profile.memory_cues,
                "notes": profile.notes,
                "created_at": datetime.utcnow().isoformat(),
                "updated_at": datetime.utcnow().isoformat()
            }
            
            profile_result = self.supabase.table(self.faces_table).insert(profile_data).execute()
            
            if not profile_result.data:
                raise HTTPException(status_code=500, detail="Failed to create face profile")
            
            person_id = profile_result.data[0]["id"]
            
            # Store embedding
            embedding_data = {
                "person_id": person_id,
                "embedding": embedding,
                "image_data": image_data,
                "model_name": "Facenet512",
                "created_at": datetime.utcnow().isoformat()
            }
            
            embedding_result = self.supabase.table(self.embeddings_table).insert(embedding_data).execute()
            
            if not embedding_result.data:
                # Rollback profile creation
                self.supabase.table(self.faces_table).delete().eq("id", person_id).execute()
                raise HTTPException(status_code=500, detail="Failed to store face embedding")
            
            return person_id
            
        except Exception as e:
            logger.error(f"Error storing face profile: {e}")
            raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    
    async def find_matching_face(self, query_embedding: List[float], 
                                threshold: float = 0.6) -> Optional[Dict[str, Any]]:
        """Find matching face in database using cosine similarity"""
        try:
            # Get all embeddings
            embeddings_result = self.supabase.table(self.embeddings_table).select("*").execute()
            
            if not embeddings_result.data:
                return None
            
            best_match = None
            best_similarity = -1
            
            for record in embeddings_result.data:
                stored_embedding = np.array(record["embedding"])
                query_emb = np.array(query_embedding)
                
                # Calculate cosine similarity
                similarity = np.dot(query_emb, stored_embedding) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(stored_embedding)
                )
                
                if similarity > best_similarity and similarity > threshold:
                    best_similarity = similarity
                    best_match = {
                        "person_id": record["person_id"],
                        "confidence": float(similarity),
                        "embedding_id": record["id"]
                    }
            
            if best_match:
                # Get person profile
                profile_result = self.supabase.table(self.faces_table).select("*").eq(
                    "id", best_match["person_id"]
                ).execute()
                
                if profile_result.data:
                    profile = profile_result.data[0]
                    best_match.update({
                        "name": profile["name"],
                        "relation": profile["relation"],
                        "memory_cues": profile["memory_cues"],
                        "notes": profile["notes"]
                    })
            
            return best_match
            
        except Exception as e:
            logger.error(f"Error finding matching face: {e}")
            raise HTTPException(status_code=500, detail=f"Database search error: {str(e)}")
