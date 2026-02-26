"""
Configuration settings for the Alzheimer's Companion Face Recognition API
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Environment variables
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("SUPABASE_URL and SUPABASE_KEY must be set in environment variables")

# Face recognition settings
FACE_RECOGNITION_MODEL = "Facenet512"
DETECTOR_BACKEND = "opencv"
SIMILARITY_THRESHOLD = 0.6

# API settings
API_TITLE = "Alzheimer's Companion Face Recognition API"
API_DESCRIPTION = "API for face recognition and memory assistance"
API_VERSION = "1.0.0"

# Server settings
HOST = "0.0.0.0"
PORT = 8000
RELOAD = True
LOG_LEVEL = "info"

# Database table names
FACES_TABLE = "face_profiles"
EMBEDDINGS_TABLE = "face_embeddings"
