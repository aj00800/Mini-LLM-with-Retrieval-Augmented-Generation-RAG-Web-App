# Mini LLM with Retrieval-Augmented Generation (RAG)

A production-ready RAG system built with Python, LangChain, FAISS, and FastAPI, featuring domain-specific question answering with open-source LLMs.

## 🎯 Features

- **Document Ingestion**: Support for PDF, TXT, and DOCX files
- **Semantic Search**: FAISS vector database with HuggingFace embeddings
- **Open-Source LLMs**: TinyLlama, Phi-2, Mistral, or Llama models
- **Async FastAPI**: High-performance REST API endpoints
- **Role-Based Access Control**: JWT authentication with admin/user roles
- **Modular Architecture**: Scalable and maintainable code structure

## 📋 Architecture

```
┌──────────────┐
│   Document   │
│    Upload    │
└──────┬───────┘
       │
       ▼
┌──────────────┐     ┌─────────────┐
│  Load & Split│────▶│  Embeddings │
│   Documents  │     │   (FAISS)   │
└──────────────┘     └─────┬───────┘
                           │
                           ▼
┌──────────────┐     ┌─────────────┐     ┌──────────┐
│ User Query   │────▶│  Retrieval  │────▶│   LLM    │
└──────────────┘     │  (Top-K)    │     │Generation│
                     └─────────────┘     └────┬─────┘
                                              │
                                              ▼
                                        ┌──────────┐
                                        │  Answer  │
                                        └──────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- 8GB+ RAM (16GB recommended for larger models)
- GPU (optional, for faster inference)

### Installation

1. **Clone/Navigate to the project**
   ```bash
   cd RAG-project
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**
   ```bash
   # Copy example env file
   cp .env.example .env
   
   # Edit .env with your settings
   # Change SECRET_KEY for production!
   ```

### Running the Application

1. **Start the server**
   ```bash
   python main.py
   ```
   
   Or with uvicorn directly:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

2. **Access the API**
   - API: http://localhost:8000
   - Interactive Docs: http://localhost:8000/docs
   - Alternative Docs: http://localhost:8000/redoc

### 🎨 Using the Web Frontend

1. Start the backend (see above)
2. Open `frontend/index.html` in your browser (just double-click it)

**Features:**
- 🔐 Simple login interface
- 📤 Document upload (admin only)
- 💬 Question & answer interface
- ✨ Clean, minimal design

**Demo Accounts:**
- Admin: `alice / admin123` (can upload + query)
- User: `bob / user123` (can query only)

## 📚 API Usage

### 1. Login

```bash
curl -X POST "http://localhost:8000/login" \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "password": "admin123"}'
```

**Default Users:**
- Admin: `alice` / `admin123`
- User: `bob` / `user123`

**Response:**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer",
  "user": {
    "username": "alice",
    "role": "admin",
    "email": "alice@example.com"
  }
}
```

### 2. Upload Document (Admin Only)

```bash
curl -X POST "http://localhost:8000/upload" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "file=@path/to/document.pdf"
```

**Response:**
```json
{
  "status": "success",
  "message": "Ingested 45 chunks from document.pdf",
  "chunks_count": 45,
  "file_name": "document.pdf"
}
```

### 3. Query the System

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the document?"}'
```

**Response:**
```json
{
  "answer": "The main topic discusses...",
  "sources": [
    {
      "content": "Relevant excerpt from document...",
      "metadata": {
        "source": "document.pdf",
        "page": 1
      }
    }
  ]
}
```

### 4. List Documents (Admin Only)

```bash
curl -X GET "http://localhost:8000/documents" \
  -H "Authorization: Bearer YOUR_TOKEN"
```

## 🏗️ Project Structure

```
RAG-project/
├── main.py              # FastAPI application & endpoints
├── auth.py              # JWT authentication & authorization
├── ingestion.py         # Document loading & embedding
├── rag_pipeline.py      # RAG chain & LLM integration
├── config.py            # Configuration & settings
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variables template
├── .gitignore          # Git ignore rules
├── README.md           # This file
├── data/
│   └── uploads/        # Uploaded documents
└── faiss_index/        # FAISS vector store (created on first upload)
```

## ⚙️ Configuration

### Environment Variables (.env)

```bash
# Security
SECRET_KEY=your-secret-key-change-in-production

# LLM Model (choose one)
LLM_MODEL_NAME=TinyLlama/TinyLlama-1.1B-Chat-v1.0
# LLM_MODEL_NAME=microsoft/phi-2
# LLM_MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.2

# Generation Parameters
MAX_NEW_TOKENS=512
TEMPERATURE=0.7
```

### Model Options

| Model | Size | RAM Required | Quality | Speed |
|-------|------|--------------|---------|-------|
| TinyLlama-1.1B | 2GB | 4GB | Good | Fast |
| Phi-2 | 5GB | 8GB | Better | Medium |
| Mistral-7B | 14GB | 16GB | Best | Slower |

### Customization (config.py)

```python
# RAG Configuration
CHUNK_SIZE = 500          # Characters per chunk
CHUNK_OVERLAP = 50        # Overlap between chunks
RETRIEVAL_K = 3           # Number of chunks to retrieve

# Embedding Model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

## 🔒 Security Best Practices

1. **Change SECRET_KEY** in `.env` for production
2. **Use HTTPS** in production environments
3. **Implement proper user database** (currently using in-memory dict)
4. **Configure CORS** appropriately in `main.py`
5. **Add rate limiting** for API endpoints
6. **Use environment-specific configs** (dev/staging/prod)

## 🧪 Testing

### Manual Testing with cURL

See API Usage section above for example commands.

### Testing with Python

```python
import requests

# Login
response = requests.post(
    "http://localhost:8000/login",
    json={"username": "alice", "password": "admin123"}
)
token = response.json()["access_token"]

# Query
response = requests.post(
    "http://localhost:8000/query",
    headers={"Authorization": f"Bearer {token}"},
    json={"question": "What is RAG?"}
)
print(response.json())
```

## 🐛 Troubleshooting

### Issue: "No module named 'torch'"
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Issue: "FAISS index not found"
- Upload at least one document before querying
- Check that `faiss_index/` directory is created

### Issue: "Out of memory"
- Use a smaller model (TinyLlama)
- Reduce `MAX_NEW_TOKENS` in `.env`
- Close other applications

### Issue: Slow inference
- Use GPU if available
- Reduce `RETRIEVAL_K` in config
- Use quantized models

## 📈 Performance Optimization

1. **GPU Acceleration**: Set `device="cuda"` in config if GPU available
2. **Model Quantization**: Use 4-bit or 8-bit quantized models
3. **Batch Processing**: Process multiple queries in batches
4. **Caching**: Implement response caching for common queries
5. **Async Processing**: Use background tasks for document ingestion

## 🛣️ Roadmap

- [ ] Add support for more document types (HTML, Markdown)
- [ ] Implement conversation history/memory
- [ ] Add support for multiple knowledge bases
- [ ] Web UI for document management
- [ ] Advanced RAG techniques (HyDE, Multi-Query)
- [ ] Integration with vector database services (Pinecone, Weaviate)
- [ ] Model fine-tuning capabilities
- [ ] Monitoring and analytics dashboard

## 📝 License

MIT License - feel free to use in your projects!

## 🤝 Contributing

Contributions welcome! Please feel free to submit issues or pull requests.

## 📧 Support

For questions or issues, please open a GitHub issue.

---

**Built with ❤️ using Python, LangChain, FAISS, and FastAPI**
