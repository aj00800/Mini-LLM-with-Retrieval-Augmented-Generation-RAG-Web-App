# rag_pipeline.py
import logging
from typing import Dict, Any, Optional
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGPipeline:
    """RAG Pipeline for question answering with retrieval"""
    
    def __init__(self):
        self.embeddings = None
        self.vectorstore = None
        self.retriever = None
        self.llm = None
        self.chain = None
        self._initialize()
    
    def _initialize(self):
        """Initialize the RAG pipeline components"""
        try:
            logger.info("Initializing RAG pipeline...")
            
            # Initialize embeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info(f"Loaded embedding model: {settings.EMBEDDING_MODEL}")
            
            # Load FAISS index if exists
            if settings.FAISS_INDEX_PATH.exists():
                self.vectorstore = FAISS.load_local(
                    str(settings.FAISS_INDEX_PATH),
                    self.embeddings
                )
                self.retriever = self.vectorstore.as_retriever(
                    search_kwargs={"k": settings.RETRIEVAL_K}
                )
                logger.info("Loaded FAISS index successfully")
            else:
                logger.warning("No FAISS index found. Upload documents first.")
            
            # Initialize LLM
            self._initialize_llm()
            
            # Create RAG chain if retriever is available
            if self.retriever:
                self._create_chain()
        
        except Exception as e:
            logger.error(f"Error initializing RAG pipeline: {str(e)}")
            raise
    
    def _initialize_llm(self):
        """Initialize the language model"""
        try:
            logger.info(f"Loading LLM: {settings.LLM_MODEL_NAME}")
            
            # Check if CUDA is available
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {device}")
            
            # Load tokenizer and model
            tokenizer = AutoTokenizer.from_pretrained(settings.LLM_MODEL_NAME)
            model = AutoModelForCausalLM.from_pretrained(
                settings.LLM_MODEL_NAME,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else None,
                low_cpu_mem_usage=True
            )
            
            # Create pipeline
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=settings.MAX_NEW_TOKENS,
                temperature=settings.TEMPERATURE,
                do_sample=True,
                top_p=0.95,
                repetition_penalty=1.15
            )
            
            self.llm = HuggingFacePipeline(pipeline=pipe)
            logger.info("LLM loaded successfully")
        
        except Exception as e:
            logger.error(f"Error loading LLM: {str(e)}")
            raise
    
    def _create_chain(self):
        """Create the RetrievalQA chain with custom prompt"""
        try:
            # Custom prompt template
            prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Answer: """
            
            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
            
            # Create chain
            self.chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": PROMPT}
            )
            logger.info("RAG chain created successfully")
        
        except Exception as e:
            logger.error(f"Error creating chain: {str(e)}")
            raise
    
    def reload(self):
        """Reload the pipeline (useful after adding new documents)"""
        logger.info("Reloading RAG pipeline...")
        self._initialize()
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG system"""
        if not self.chain:
            return {
                "answer": "No documents have been indexed yet. Please upload documents first.",
                "sources": [],
                "error": "No index available"
            }
        
        try:
            # Run the chain
            result = self.chain({"query": question})
            
            # Format response
            return {
                "answer": result["result"],
                "sources": [
                    {
                        "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                        "metadata": doc.metadata
                    }
                    for doc in result["source_documents"]
                ]
            }
        
        except Exception as e:
            logger.error(f"Error during query: {str(e)}")
            return {
                "answer": "An error occurred while processing your query.",
                "sources": [],
                "error": str(e)
            }

# Global instance
_rag_pipeline: Optional[RAGPipeline] = None

def get_rag_pipeline() -> RAGPipeline:
    """Get or create the global RAG pipeline instance"""
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline

def load_rag_chain():
    """Legacy function for backward compatibility"""
    return get_rag_pipeline().chain