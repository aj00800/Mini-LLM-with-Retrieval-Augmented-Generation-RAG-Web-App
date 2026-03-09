# main.py
from fastapi import FastAPI, UploadFile, Depends, HTTPException, Header, status, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import Optional, List, Dict
import shutil
import logging
from pathlib import Path

from ingestion import DocumentIngestion
from rag_pipeline import get_rag_pipeline, RAGPipeline
from auth import authenticate_user, create_token, decode_token
from config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Security scheme for Swagger UI
security = HTTPBearer()

# Pydantic models
class LoginRequest(BaseModel):
    username: str
    password: str

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict]
    error: Optional[str] = None

class UploadResponse(BaseModel):
    status: str
    message: str
    chunks_count: int
    file_name: Optional[str] = None

# Create FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=settings.API_DESCRIPTION
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
rag_pipeline: Optional[RAGPipeline] = None
document_ingestion: Optional[DocumentIngestion] = None

@app.on_event("startup")
async def startup():
    """Initialize application on startup"""
    global rag_pipeline, document_ingestion
    try:
        logger.info("Starting up RAG application...")
        
        # Initialize document ingestion
        document_ingestion = DocumentIngestion()
        logger.info("Document ingestion initialized")
        
        # Don't load RAG pipeline at startup - load on first query instead
        # This makes startup faster and allows document upload first
        logger.info("RAG pipeline will be loaded on first query")
        
        logger.info("Application startup complete!")
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        # Don't fail startup - allow API to run for document upload

@app.on_event("shutdown")
async def shutdown():
    """Cleanup on shutdown"""
    logger.info("Shutting down RAG application...")

# Health check endpoint
@app.get("/")
async def root():
    """Root endpoint - health check"""
    return {
        "status": "healthy",
        "message": "RAG System API is running",
        "version": settings.API_VERSION,
        "index_available": settings.FAISS_INDEX_PATH.exists()
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "components": {
            "rag_pipeline": rag_pipeline is not None,
            "document_ingestion": document_ingestion is not None,
            "faiss_index": settings.FAISS_INDEX_PATH.exists()
        }
    }

# --- Authentication ---
@app.post("/login")
async def login(request: LoginRequest):
    """Login endpoint - returns JWT token"""
    user = authenticate_user(request.username, request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )
    
    token = create_token(user["username"], user["role"])
    logger.info(f"User {request.username} logged in successfully")
    
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "username": user["username"],
            "role": user["role"],
            "email": user.get("email")
        }
    }

# --- Dependency: Role-based access control ---
def require_role(required_role: str):
    """Dependency to require a specific role"""
    def dependency(credentials: HTTPAuthorizationCredentials = Depends(security)):
        try:
            # Extract token from credentials
            token = credentials.credentials
            payload = decode_token(token)
            
            # Check role
            if payload["role"] != required_role and required_role != "any":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Insufficient permissions. Required role: {required_role}"
                )
            
            return payload
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Auth error: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate credentials"
            )
    
    return dependency

# --- Document Upload (Admin only) ---
@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    user: dict = Depends(require_role("admin"))
):
    """Upload and ingest a document (PDF, TXT, DOCX)"""
    try:
        # Validate file type
        allowed_extensions = {".pdf", ".txt", ".docx", ".doc"}
        file_extension = Path(file.filename).suffix.lower()
        
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Save uploaded file
        file_path = settings.UPLOADS_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"File {file.filename} uploaded by {user['sub']}")
        
        # Ingest document
        result = document_ingestion.ingest_document(str(file_path))
        
        if result["status"] == "success":
            # Reload RAG pipeline with new documents (if already initialized)
            global rag_pipeline
            if rag_pipeline is not None:
                rag_pipeline.reload()
                logger.info(f"RAG pipeline reloaded after ingesting {file.filename}")
            else:
                logger.info(f"RAG pipeline not yet initialized - will load on first query")
        
        return UploadResponse(**result)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error uploading document: {str(e)}"
        )

# --- Query Endpoint (Authenticated users) ---
@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    user: dict = Depends(require_role("any"))
):
    """Query the RAG system with a question"""
    try:
        global rag_pipeline
        
        # Lazy load RAG pipeline on first query
        if not rag_pipeline:
            logger.info("Loading RAG pipeline for first query...")
            rag_pipeline = get_rag_pipeline()
            logger.info("RAG pipeline loaded successfully")
        
        logger.info(f"Query from {user['sub']}: {request.question}")
        
        # Get answer from RAG pipeline
        result = rag_pipeline.query(request.question)
        
        return QueryResponse(**result)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )

# --- Admin endpoints ---
@app.get("/documents")
async def list_documents(user: dict = Depends(require_role("admin"))):
    """List all uploaded documents"""
    try:
        documents = list(settings.UPLOADS_DIR.glob("*"))
        return {
            "documents": [
                {
                    "name": doc.name,
                    "size": doc.stat().st_size,
                    "modified": doc.stat().st_mtime
                }
                for doc in documents if doc.is_file()
            ]
        }
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.delete("/documents/{filename}")
async def delete_document(
    filename: str,
    user: dict = Depends(require_role("admin"))
):
    """Delete an uploaded document"""
    try:
        file_path = settings.UPLOADS_DIR / filename
        if not file_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )
        
        file_path.unlink()
        logger.info(f"Document {filename} deleted by {user['sub']}")
        
        return {"status": "success", "message": f"Document {filename} deleted"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
