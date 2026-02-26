"""
Pydantic models for the Alzheimer's Companion Face Recognition API
"""
from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field


class PersonProfile(BaseModel):
    name: str = Field(..., description="Full name of the person")
    relation: str = Field(..., description="Relationship to the patient")
    memory_cues: List[str] = Field(default=[], description="Memory cues to help patient remember")
    notes: Optional[str] = Field(None, description="Additional notes")


class RecognitionResponse(BaseModel):
    recognized: bool
    confidence: Optional[float] = None
    person_id: Optional[str] = None
    name: Optional[str] = None
    relation: Optional[str] = None
    memory_cues: Optional[List[str]] = None
    notes: Optional[str] = None
    message: str


class AddFaceResponse(BaseModel):
    success: bool
    person_id: Optional[str] = None
    message: str


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str
