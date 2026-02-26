"""
Modular main application file for the Alzheimer's Companion Face Recognition API
"""
import logging
from fastapi import FastAPI, Depends, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client, Client
import uvicorn

from config import (
    SUPABASE_URL, SUPABASE_KEY, API_TITLE, API_DESCRIPTION, API_VERSION,
    HOST, PORT, RELOAD, LOG_LEVEL
)
from models import RecognitionResponse, AddFaceResponse, HealthResponse
from database import DatabaseManager
from face_recognition import FaceRecognitionService
from api_routes import APIRoutes

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Supabase client
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Initialize services
db_manager = DatabaseManager(supabase)
face_service = FaceRecognitionService()
api_routes = APIRoutes(db_manager, face_service)

# Dependency to get database manager
async def get_db_manager() -> DatabaseManager:
    return db_manager

# API Endpoints
@app.on_event("startup")
async def startup_event():
    """Initialize database tables on startup"""
    await db_manager.create_tables_if_not_exist()
    logger.info("Face Recognition API started successfully")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return await api_routes.health_check()

@app.post("/recognize_face", response_model=RecognitionResponse)
async def recognize_face(file: UploadFile = File(...), db: DatabaseManager = Depends(get_db_manager)):
    """Recognize a face from uploaded image"""
    return await api_routes.recognize_face(file)

@app.post("/add_face", response_model=AddFaceResponse)
async def add_face(file: UploadFile = File(...), name: str = Form(...), relation: str = Form(...), 
                  memory_cues: str = Form("[]"), notes: str = Form(None), 
                  db: DatabaseManager = Depends(get_db_manager)):
    """Add a new face to the database"""
    return await api_routes.add_face(file, name, relation, memory_cues, notes)

@app.get("/profiles")
async def list_profiles(db: DatabaseManager = Depends(get_db_manager)):
    """List all stored profiles (for management purposes)"""
    return await api_routes.list_profiles()

@app.delete("/profiles/{person_id}")
async def delete_profile(person_id: str, db: DatabaseManager = Depends(get_db_manager)):
    """Delete a profile and its associated embeddings"""
    return await api_routes.delete_profile(person_id)

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=RELOAD,
        log_level=LOG_LEVEL
    )
