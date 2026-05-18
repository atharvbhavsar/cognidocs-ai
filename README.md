# CogniDocs AI

A comprehensive AI-powered document processing and research platform combining OCR, embeddings, knowledge graphs, and intelligent generation capabilities.

## Features

- **Document Ingestion & Processing**
  - Multi-format document support (PDF, images, text)
  - Optical Character Recognition (OCR) for scanned documents
  - Smart document chunking and embedding
  - Chromatic database for efficient storage and retrieval

- **Knowledge Extraction**
  - Concept extraction and hierarchy building
  - Relationship extraction and graph generation
  - Vision analysis for document understanding
  - Intelligent document categorization

- **AI-Powered Generation**
  - Content generation using Cohere LLM
  - Mind map generation from documents
  - Video script generation
  - Text-to-speech synthesis (Kokoro TTS)

- **Research Platform**
  - Interactive web frontend for document exploration
  - Chat-based interface for document interaction
  - Real-time data querying and analysis
  - Knowledge graph visualization

## Project Structure

```
document-edi2/          # Main application
├── main.py             # Entry point
├── requirements.txt    # Dependencies
├── ingestion/          # Document processing modules
│   ├── chunker.py
│   ├── embedder.py
│   ├── image_captioner.py
│   └── ocr_parser.py
├── generation/         # AI generation modules
│   ├── cohere_llm.py
│   ├── concept_extractor.py
│   ├── mindmap_generator.py
│   └── video_script_generator.py
├── workers/            # Background job processing
│   ├── celery_app.py
│   └── tasks.py
├── frontend/           # Web interface
│   ├── index.html
│   ├── app.js
│   └── style.css
└── chroma_db/          # Vector database storage
```

## Setup & Installation

### Prerequisites
- Python 3.8+
- Node.js (for frontend development)
- Docker & Docker Compose (optional)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/atharvbhavsar/cognidocs-ai.git
   cd cognidocs-ai
   ```

2. **Set up Python environment**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   cd document-edi2
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   # Create .env file with your API keys
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Initialize database**
   ```bash
   python main.py
   ```

## Usage

### Running the Application
```bash
cd document-edi2
python main.py
```

### Using the Web Interface
Open your browser and navigate to `http://localhost:5000` (or your configured port)

### Processing Documents
```python
from ingestion.chunker import Chunker
from ingestion.embedder import Embedder

chunker = Chunker()
embedder = Embedder()

# Process your documents
chunks = chunker.chunk_document("document.pdf")
embeddings = embedder.embed(chunks)
```

### Generating Content
```python
from generation.mindmap_generator import MindmapGenerator

generator = MindmapGenerator()
mindmap = generator.generate("Your document text")
```

## Testing

Run the test files to verify functionality:
```bash
python test_query.py
python test_endpoint.py
python test_cohere.py
```

## API Documentation

### Chat Endpoint
- **POST** `/api/chat` - Send a message and get a response based on indexed documents

### Document Upload
- **POST** `/api/upload` - Upload a document for processing

### Search
- **GET** `/api/search?q=query` - Search indexed documents

## Database

The project uses **Chroma** as the vector database for efficient semantic search and retrieval. Embeddings are stored with metadata for quick access.

## Technology Stack

- **Backend**: Python, Flask/FastAPI
- **AI/ML**: Cohere LLM, embeddings, OCR
- **Database**: Chroma (vector), SQLite (metadata)
- **Frontend**: HTML5, JavaScript, CSS3
- **Task Queue**: Celery
- **Containerization**: Docker & Docker Compose

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Environment Variables

Create a `.env` file in the `document-edi2` directory with the following (this file should NOT be committed):

```
COHERE_API_KEY=your_key_here
DATABASE_URL=your_db_url
FLASK_ENV=development
LLM_MODEL=command-r
```

## Troubleshooting

- **Import errors**: Ensure all dependencies are installed (`pip install -r requirements.txt`)
- **Database errors**: Check Chroma database initialization
- **API key issues**: Verify environment variables are set correctly
- **See logs**: Check `error_log.txt` for detailed error messages

## License

This project is licensed under the MIT License - see LICENSE file for details

## Contact & Support

For issues, questions, or contributions, please open an issue on the GitHub repository.

---

**Author**: Atharv Bhavsar  
**Repository**: https://github.com/atharvbhavsar/cognidocs-ai
