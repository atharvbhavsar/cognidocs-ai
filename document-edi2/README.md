# CogniDocs 🧠🚀
### *The Dynamic AI Knowledge Navigator & Multimodal Educational OS*

CogniDocs is a high-performance, real-time, multimodal educational platform that transforms static PDFs and textbooks into interactive semantic learning graphs and visual AI tutorials. By mapping complex relationships between topics, CogniDocs acts as an intelligent AI Teacher that helps students navigate knowledge visually and intuitively.

---

## 🌟 Key Features

### 1. 🧠 Dynamic Semantic Graph
* **Interactive Relationship Mapping:** Automatically extracts prerequisites, builds-on dependencies, and semantic relations between concepts.
* **NetworkX Integration:** Backed by a robust graph-theory engine that organizes concepts mathematically.
* **Beautiful Vis.js Frontend:** A highly polished, responsive canvas with custom nodes (Concepts, Prerequisites, Diagrams, Tables) and "marching ants" blinking active-flow animations.
* **Custom Layout Controls:** Full support for horizontal hierarchical flow (LR layout), zoom-in/out, fit-screen, and distraction-free fullscreen mode.

### 2. ⚡ Zero-Latency Orchestration
* **Redis In-Memory Caching:** Automatically caches textbook hierarchies and semantic subgraphs to reduce rendering latency to absolute zero.
* **Frontend Preloading Queue:** Proactively warms up the cache in the background for adjacent nodes, ensuring seamless, instantaneous navigation.

### 3. 🖼️ Multimodal Visual Retrieval
* **Direct PDF Asset Extraction:** Instantly retrieves and renders actual figures, diagrams, and cropped screenshots from the source PDF using bounding-box extraction.
* **Clean Data Tables:** Automatically parses, formats, and displays relational tables from the textbook right inside the interactive learning sidebar.

### 4. 🎓 AI Teacher Insight Panel
* **Structured Learning Path:** Generates a structured educational dashboard for every topic including a **One-Sentence Definition**, **Deep Explanation**, **Real-world Examples**, and a **Learning Path**.
* **Zero-Hallucination Fallback:** Grounded fully in the document's semantic chunks via hybrid search, with a robust LLM fallback system to guarantee high-quality educational guidance.
* **Source Material Mapping:** Explicitly links concepts back to their exact source pages in the PDF for academic verification.

---

## 🛠️ Tech Stack

### Backend
* **FastAPI:** High-performance, asynchronous REST API.
* **ChromaDB:** Vector database for semantic and hybrid search.
* **Redis:** High-speed in-memory caching layer.
* **Celery:** Distributed task queue for handling heavy document OCR and parsing.
* **NetworkX:** Python library for creating and manipulating complex networks.
* **PyMuPDF:** Premium layout-aware PDF parsing and visual asset extraction.

### Frontend
* **HTML5 & Vanilla CSS3:** Modern premium design utilizing dark mode glassmorphism and smooth micro-animations.
* **Vis.js Network:** High-performance canvas library for rendering the semantic graph.
* **Lucide Icons & Marked.js:** Sleek iconography and dynamic Markdown parsing.

---

## 📈 System Architecture

```mermaid
graph TD
    A[Upload PDF Textbook] --> B[Celery Parsing Worker]
    B --> C[PyMuPDF Visual & Text Extraction]
    C --> D[ChromaDB Hybrid Vector Store]
    C --> E[Redis Hierarchy & Graph Cache]
    F[User Clicks Topic] --> G[FastAPI Hybrid Search]
    G --> H[Retrieve Nearby Text, Diagrams, & Tables]
    H --> I[AI Teacher LLM Prompt Grounding]
    I --> J[Multimodal AI Insight Panel]
    F --> K[NetworkX Semantic Graph Generator]
    K --> L[Interactive vis.js Graph Canvas]
```

---

## 🚀 Getting Started

### Prerequisites
* Python 3.10+
* Docker & Docker Compose (optional)
* Redis Server (listening on `localhost:6379`)
* OpenAI API Key or compatible LLM provider

### Ingestion & Run

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/atharvbhavsar/CogniDocs.git
   cd CogniDocs
   ```

2. **Configure Environment Variables:**
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your-api-key-here
   REDIS_URL=redis://localhost:6379/0
   CHROMA_DB_PATH=./chroma_db
   UPLOAD_DIR=./data/uploads
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start Background Workers (Celery):**
   ```bash
   celery -A workers.celery_app worker --pool=solo --loglevel=info
   ```

5. **Run FastAPI Application Server:**
   ```bash
   uvicorn main:app --reload
   ```

6. **Launch UI:**
   Simply open `frontend/navigator.html` in any modern web browser or host it via a simple static file server.

---

## 🎨 Interactive Layout Legend

* 🟪 **Focus Topic:** The central node being studied.
* 🟧 **Prerequisite:** Foundation concepts that should be learned first.
* 🟦 **Builds On / Leads To:** Advanced topics that build on this concept.
* 🟩 **Semantic Neighbor:** Conceptually related topics from other units.
* 🖼️ **Diagram / Table:** Direct visual links to textbook illustrations and schemas.

---

*CogniDocs transforms textbooks into live, navigable universes. Say goodbye to static page-flipping and hello to visual, interactive educational mastery!* 🚀