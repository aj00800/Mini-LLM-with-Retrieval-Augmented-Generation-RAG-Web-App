# ingestion.py
import os
import logging
from pathlib import Path
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentIngestion:
    """Handle document loading, splitting, and indexing"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_document(self, file_path: str) -> List[Document]:
        """Load a document based on its file extension"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        
        try:
            if extension == ".pdf":
                loader = PyPDFLoader(str(file_path))
            elif extension == ".txt":
                loader = TextLoader(str(file_path), encoding='utf-8')
            elif extension in [".docx", ".doc"]:
                loader = Docx2txtLoader(str(file_path))
            else:
                raise ValueError(f"Unsupported file type: {extension}")
            
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages/sections from {file_path.name}")
            return documents
        
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            raise
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into smaller chunks"""
        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")
        return chunks
    
    def create_or_update_vectorstore(self, chunks: List[Document]) -> FAISS:
        """Create new vectorstore or update existing one"""
        try:
            # Try to load existing vectorstore
            if settings.FAISS_INDEX_PATH.exists():
                logger.info("Loading existing FAISS index...")
                vectorstore = FAISS.load_local(
                    str(settings.FAISS_INDEX_PATH),
                    self.embeddings
                )
                # Add new documents to existing index
                vectorstore.add_documents(chunks)
                logger.info(f"Added {len(chunks)} chunks to existing index")
            else:
                # Create new vectorstore
                logger.info("Creating new FAISS index...")
                vectorstore = FAISS.from_documents(chunks, self.embeddings)
                logger.info(f"Created new index with {len(chunks)} chunks")
            
            # Save to disk
            vectorstore.save_local(str(settings.FAISS_INDEX_PATH))
            logger.info(f"Saved index to {settings.FAISS_INDEX_PATH}")
            
            return vectorstore
        
        except Exception as e:
            logger.error(f"Error creating/updating vectorstore: {str(e)}")
            raise
    
    def ingest_document(self, file_path: str) -> Dict[str, any]:
        """Complete ingestion pipeline for a single document"""
        try:
            # Load document
            documents = self.load_document(file_path)
            
            # Split into chunks
            chunks = self.split_documents(documents)
            
            # Create/update vectorstore
            vectorstore = self.create_or_update_vectorstore(chunks)
            
            return {
                "status": "success",
                "message": f"Ingested {len(chunks)} chunks from {Path(file_path).name}",
                "chunks_count": len(chunks),
                "file_name": Path(file_path).name
            }
        
        except Exception as e:
            logger.error(f"Ingestion failed: {str(e)}")
            return {
                "status": "error",
                "message": str(e),
                "chunks_count": 0,
                "file_name": Path(file_path).name
            }

def ingest_documents(file_path: str) -> str:
    """Legacy function for backward compatibility"""
    ingestion = DocumentIngestion()
    result = ingestion.ingest_document(file_path)
    if result["status"] == "success":
        return result["message"]
    else:
        raise Exception(result["message"])