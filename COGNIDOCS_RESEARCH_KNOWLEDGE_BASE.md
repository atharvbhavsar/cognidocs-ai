# COGNIDOCS RESEARCH KNOWLEDGE BASE: Multimodal AI Learning Operating System

This document serves as the comprehensive technical foundation for the CogniDocs project, detailed for the purpose of generating an IEEE-standard research paper. It describes a system designed to transform static documents into an interactive, semantic learning environment.

---

## 1. Project Overview
**CogniDocs** is an enterprise-grade AI Learning Operating System (OS) that leverages Multimodal Retrieval Augmented Generation (RAG) to convert unstructured documents (PDFs, Images) into structured, navigable knowledge bases.

### Core Concept: The AI Knowledge Navigator
Unlike traditional PDF chatbots that provide linear text responses, CogniDocs treats a document as a **Semantic Learning Space**. It doesn't just answer questions; it maps the conceptual dependencies of a subject, allowing students and researchers to navigate knowledge non-linearly through a semantic graph.

### Key Innovations
- **Semantic Learning OS**: A shift from "Question $\rightarrow$ Answer" to "Topic $\rightarrow$ Context $\rightarrow$ Dependency $\rightarrow$ Visual $\rightarrow$ Video".
- **Multimodal Intelligence**: Simultaneous processing of text, tables, and diagrams using a hybrid embedding space.
- **Educational Augmentation**: Automated generation of teaching structures (Definition, Prerequisites, Examples) grounded in the source material.

---

## 2. Problem Statement
Traditional AI-driven document interaction suffers from several critical failures:
- **Linearity of PDF Chatbots**: Existing systems treat PDFs as flat text strings, losing the hierarchical structure and visual context (tables, diagrams).
- **RAG Hallucinations & Poor Grounding**: Lack of rigorous grounding often leads to "vibes-based" answers rather than evidence-based retrieval.
- **The "Context Gap" in Learning**: Static RAG doesn't understand *educational flow*. It cannot tell a user, "Before understanding Topic B, you must first grasp Topic A."
- **Visual Information Loss**: Most systems ignore the semantic value of diagrams and flowcharts, which are often the most critical parts of technical documents.

---

## 3. Proposed Solution: CogniDocs
CogniDocs proposes a **Multimodal Semantic Learning Framework** consisting of:
- **AI Semantic Navigator**: A dynamic graph-based interface that visualizes conceptual relationships.
- **Multimodal Retrieval**: A hybrid system combining Sentence-Transformers (text) and CLIP (images) within a unified ChromaDB vector space.
- **Educational Insight Engine**: An LLM-driven "Teacher Mode" that structures data into pedagogical formats.
- **Asynchronous Learning Pipeline**: A Celery-backed architecture for handling massive document ingestion and video synthesis.

---

## 4. Mathematical Framework & Algorithmic Foundations
To ensure academic rigor, CogniDocs implements several mathematical models for semantic mapping and retrieval optimization.

### 4.1 Semantic Similarity via Cosine Distance
The relationship between any two concepts $\mathbf{A}$ and $\mathbf{B}$ (text chunks or topic names) is determined by the cosine similarity of their embeddings in a high-dimensional latent space:
$$\text{sim}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$
This similarity score is used to identify "Semantic Neighbors" in the knowledge graph and to rank retrieved chunks.

### 4.2 Reciprocal Rank Fusion (RRF)
To combine results from multiple query variants (Multi-Query Expansion) and hybrid search passes (Vector + Keyword), CogniDocs employs RRF. This avoids the need for fine-tuning weights between different retrieval methods:
$$RRFscore(d) = \sum_{r \in R} \frac{1}{k + r(d)}$$
Where:
- $R$ is the set of rank lists.
- $r(d)$ is the rank of document $d$ in a given list.
- $k$ is a constant (typically $60$) to mitigate the impact of high-ranking documents.

### 4.3 Graph Topology & Centrality
The global knowledge graph $\mathcal{G} = (V, E)$ is analyzed to identify core educational anchors. The **Degree Centrality** $C_D$ of a concept node $v$ is computed to identify "Key Concepts":
$$C_D(v) = \frac{\text{deg}(v)}{N-1}$$
Where $\text{deg}(v)$ is the number of edges connected to node $v$, and $N$ is the total number of nodes. Nodes exceeding a threshold (e.g., $C_D > 0.05$) are marked as `isKeyConcept`.

### 4.4 Multimodal Confidence Scoring
The final confidence of a generated answer is a weighted linear combination of retrieval signals and LLM-based grounding:
$$\text{Confidence} = \alpha \cdot \overline{S}_{retrieval} + \beta \cdot \overline{S}_{rerank} + \gamma \cdot S_{grounding}$$
Where $\alpha=0.5, \beta=0.3, \gamma=0.2$, and $\overline{S}$ represents the average score of top-k candidates.

---

## 5. Full System Architecture

### 5.1 System Flow Diagrams

#### A. Multimodal Ingestion Pipeline
```mermaid
graph TD
    A[PDF/Image Upload] --> B[OCR + Layout Parsing]
    B --> C[Semantic Cleaning]
    C --> D[Topic Extraction]
    D --> E[Hierarchical Chunking]
    E --> F{Content Type}
    F -- Text --> G[Sentence-Transformers Embeddings]
    F -- Visual --> H[CLIP Image Embeddings]
    G --> I[ChromaDB Vector Store]
    H --> I
    I --> J[Document Metadata Index]
```

#### B. Semantic Retrieval & Generation Flow
```mermaid
graph TD
    Q[User Query] --> QE[Multi-Query Expansion]
    QE --> HS[Hybrid Search: Vector + Keyword]
    HS --> RRF[Reciprocal Rank Fusion]
    RRF --> RR[LLM Reranking - Top K]
    RR --> GC[Grounding Validation]
    GC --> Gen[Teacher-Mode Generation]
    Gen --> Out[Structured Educational Response]
```

#### C. Semantic Graph Synthesis
```mermaid
graph TD
    T[Target Topic] --> HE[Hierarchy Analysis]
    HE --> PR[Prerequisite Detection]
    HE --> DE[Dependent Detection]
    T --> CS[Cosine Similarity Search]
    CS --> SN[Semantic Neighbor Identification]
    T --> VS[Visual Asset Mapping]
    VS --> VA[Diagram/Table Attachment]
    PR --> G[NetworkX DiGraph Construction]
    DE --> G
    SN --> G
    VA --> G
    G --> Vis[React Flow Visualization]
```

### 5.2 Detailed Stage Analysis
1. **Multimodal OCR & Parsing**: Uses a pipeline of `PyMuPDF` (for text/layout), `pdfplumber` (for tables), and `pytesseract` (for image-text). This ensures layout-aware extraction.
2. **Hierarchical Chunking**: Documents are split into a parent-child hierarchy. Text is chunked semantically, while images are treated as distinct visual chunks mapped to their original page coordinates.
3. **Embedding Generation**: 
   - **Text**: `all-MiniLM-L6-v2` (Sentence-Transformers) for dense semantic vectors.
   - **Visuals**: `CLIP` (Contrastive Language-Image Pre-training) to map images and text into the same latent space.
4. **Vector Storage**: `ChromaDB` is used to store embeddings with rich metadata (page number, chunk type, user ID).
5. **Semantic Retrieval**: Implements **Reciprocal Rank Fusion (RRF)** across multiple query variants (Multi-Query Expansion) to maximize recall.
6. **Graph Generation**: A `NetworkX` DiGraph is constructed based on sequential position (curriculum flow) and cosine similarity (cross-unit semantic links).
7. **Video Generation**: LLM generates a scene-by-scene script, synthesized into audio via `Kokoro TTS` and rendered asynchronously.

---

## 5. AI Semantic Graph Engine
The Graph Engine transforms a flat document into a topological map of knowledge.

### Implementation Logic
- **Node Generation**: Nodes are extracted using a `HierarchyExtractor` that identifies Units $\rightarrow$ Sections $\rightarrow$ Topics.
- **Relationship Mapping**:
  - **Prerequisites**: Edges created from nodes appearing immediately before the target in the document flow.
  - **Dependents**: Edges created to nodes appearing immediately after.
  - **Semantic Neighbors**: Calculated using **Cosine Similarity** between the center topic embedding and all other topic embeddings in the document.
- **Focused Subgraphs**: To prevent "hairball" visualizations, the engine generates a focused subgraph (5-12 nodes) centered around the user's current topic.
- **Visual Asset Integration**: Diagrams and tables identified in ChromaDB are attached as "Visual Asset" nodes to the core concept.

**Tech Stack**: `NetworkX` (Graph Logic), `SentenceTransformers` (Similarity), `React Flow/Vis-Network` (Frontend Rendering).

---

## 6. Multimodal Retrieval System
CogniDocs implements a "Vision-First" retrieval strategy.

### Component Logic
- **Hybrid Search**: Combines vector search (semantic meaning) and keyword search (exact term matching) to ensure precision for technical terms.
- **Vision-Language Mapping**: When a user asks about a "diagram," the system uses CLIP embeddings to find the most relevant visual chunk.
- **Region-Specific Analysis**: Allows users to select a Bounding Box (`bbox`) on a PDF page. The system crops the image and sends it to `Gemini 2.0 Flash` for deep visual reasoning grounded in the surrounding text context.
- **Visual Grounding**: Every image returned is mapped back to its exact page and coordinates, ensuring 100% source traceability.

**Libraries**: `PyMuPDF`, `PIL`, `ChromaDB`, `Gemini Vision API`.

---

## 7. AI Insight Engine
The "Teacher Mode" transforms raw retrieved chunks into a pedagogical experience.

### Pedagogical Pipeline
The system uses a structured prompt to force the LLM into a specific educational format:
1. **Definition**: A concise, one-sentence anchor.
2. **Explanation**: Detailed conceptual breakdown.
3. **Examples**: Real-world application scenarios.
4. **Prerequisites**: Identifying gaps in the user's knowledge.

### Grounding & Validation
To prevent hallucinations, the engine employs a **Grounding Check**. The LLM must validate that its answer is supported by the provided context chunks. A confidence score is calculated based on retrieval scores and grounding overlap.

---

## 8. Educational Video Generation Pipeline
CogniDocs enables the transition from reading to watching.

### Workflow
- **Scripting**: `video_script_generator.py` uses the LLM to break a topic into scenes, specifying visual cues and narration text.
- **Audio Synthesis**: `kokoro_tts.py` implements a high-fidelity Text-to-Speech system to generate natural-sounding educational narration.
- **Asynchronous Rendering**: Because video synthesis is compute-intensive, it is offloaded to **Celery workers** with **Redis** as the message broker.
- **Composition**: Scenes are sequenced with synchronized subtitles and visual references from the document.

**Stack**: `Gemini Flash` (Scripting), `Kokoro TTS` (Audio), `Celery/Redis` (Orchestration).

---

## 9. NLP + Multilingual System
The system is designed for global accessibility.

- **Semantic Embeddings**: Uses multilingual-capable transformers to ensure that concepts are mapped correctly regardless of the input language.
- **Text Cleaning**: A strict second-pass filter (`_is_clean_concept`) removes OCR artifacts and structural noise from the topic hierarchy.
- **Query Expansion**: Automatically generates variants of the user's query to capture different terminologies of the same concept.

---

## 10. Memory System
CogniDocs maintains a stateful learning journey.

- **Session Persistence**: User conversations are stored in `chat_db.py` (PostgreSQL/JSON), allowing users to return to a topic over time.
- **Contextual Memory**: The system tracks the `last_topic`, `last_page`, and `last_figure` visited, injecting this state into follow-up queries to maintain coherence.
- **Vector Memory**: The ChromaDB store acts as the "long-term memory" of the document, while the session history acts as "short-term working memory."

---

## 11. UI/UX Architecture
The interface is designed as a "Knowledge Cockpit."

- **Hierarchical Navigation**: A sidebar that reflects the document's physical structure.
- **Semantic Visualizer**: A central canvas where the Knowledge Graph is rendered, allowing users to "jump" between related concepts.
- **AI Insight Panel**: A slide-over panel providing the structured "Teacher Mode" analysis.
- **PDF-Visual Sync**: A split-screen view where clicking a graph node automatically scrolls the PDF to the exact page and highlights the relevant region.

**Stack**: `React`, `Tailwind CSS`, `Framer Motion` (for smooth semantic transitions).

---

## 12. Performance Optimization
To handle large-scale technical documents, CogniDocs employs:
- **Redis Caching**: The document hierarchy and generated graphs are cached in Redis to avoid redundant LLM calls.
- **Lazy Loading**: Page images are rendered on-demand and cached locally.
- **Batch Embedding**: Text chunks are embedded in batches to maximize GPU/CPU utilization.
- **RRF Fusion**: Reciprocal Rank Fusion reduces the noise of multi-query retrieval, ensuring only the most relevant context reaches the LLM.

---

## 13. Scalability Design
- **Distributed Workers**: Use of `Celery` allows the ingestion pipeline to scale horizontally. Multiple workers can process different pages of a 2000-page PDF in parallel.
- **Vector Indexing**: ChromaDB's efficient indexing allows for sub-second retrieval across millions of chunks.
- **Stateless Backend**: The FastAPI backend is stateless, allowing it to be deployed in containerized environments (Docker) and scaled behind a load balancer.

---

## 14. Security Architecture
- **User Isolation**: Every record in the vector database and the SQL database is tagged with a `user_id`, ensuring that documents uploaded by one user are invisible to others.
- **API Protection**: Implementation of session-based tokens and CORS restrictions to prevent unauthorized access to the multimodal endpoints.
- **Document Sandboxing**: Uploaded files are stored in isolated directories with UUID-based naming to prevent filename collisions and directory traversal attacks.

---

## 15. Novel Contributions & Theoretical Framework

CogniDocs introduces three primary contributions to the field of Multimodal RAG and AI-driven education:

### 15.1 Dynamic Semantic Curriculum Mapping (DSCM)
Unlike static RAG systems, CogniDocs implements **DSCM**. This is a novel approach where the system autonomously derives the pedagogical structure of a document. By synthesizing the linear order of information (Sequential Position) with high-dimensional semantic similarity (Cosine Distance), the system identifies **prerequisite** and **dependent** concepts. 
- **Theoretical Shift**: Moving from *information retrieval* to *curriculum reconstruction*.
- **Implementation**: $\text{Edge}(u, v)$ is created if $u$ precedes $v$ in the hierarchy OR $\text{sim}(u, v) > \tau$.

### 15.2 Multimodal "Teacher-Mode" Logic
The system replaces generic LLM responses with a **Structured Educational Framework**. It enforces a strict pedagogical output format: $\text{Definition} \rightarrow \text{Detailed Explanation} \rightarrow \text{Empirical Examples} \rightarrow \text{Prerequisite Knowledge}$.
- **Innovation**: This ensures that the AI does not just answer a query but guides the user through a structured learning path, reducing cognitive load and improving conceptual retention.

### 15.3 Integrated Visual-to-Knowledge Feedback Loop
CogniDocs implements a closed-loop system where visual assets are not just supplementary but are first-class citizens of the knowledge graph. 
- **Visual Grounding**: Using CLIP and Gemini Vision, the system allows users to interact with specific visual regions (BBox) to trigger a re-generation of the semantic graph and the creation of an educational video for that specific visual entity.
- **Impact**: This solves the "lost context" problem where visual information is typically disconnected from the textual answer in traditional RAG systems.

---

## 16. Future Scope
- **Collaborative Learning**: Real-time shared semantic graphs for classrooms.
- **Interactive Quizzing**: AI-generated assessments based on the "Prerequisites" identified in the graph.
- **AR/VR Navigation**: Projecting the semantic knowledge graph into a 3D space for immersive learning.
- **Voice-Driven Tutoring**: Fully integrated voice-to-voice interaction using the Kokoro TTS and a speech-to-text frontend.

---

## 17. Tech Stack Summary

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend** | React, Tailwind, Vite | User Interface & Graph Visualization |
| **API Framework** | FastAPI (Python) | High-performance asynchronous backend |
| **LLM** | Cohere Command-R+, Gemini 2.0 Flash | Generation, Vision Analysis, Scripting |
| **Vector DB** | ChromaDB | Multimodal Embedding Storage |
| **Embeddings** | Sentence-Transformers, CLIP | Text and Image Semantic Mapping |
| **Graph Engine** | NetworkX | Relationship Mapping & Centrality Analysis |
| **OCR/Parsing** | PyMuPDF, pdfplumber, Tesseract | Layout-aware multimodal extraction |
| **Audio/Video** | Kokoro TTS, Remotion/FFmpeg | Educational content synthesis |
| **Task Queue** | Celery, Redis | Async pipeline and caching |
| **Database** | PostgreSQL | User and Session persistence |

---

## 18. Folder Structure Explanation
- `document-edi2/main.py`: The central nervous system. Handles API routing, multimodal RAG logic, and session management.
- `document-edi2/ingestion/`: The "Data Factory". Contains logic for OCR (`ocr_parser.py`), chunking (`chunker.py`), and embedding (`embedder.py`, `image_embedder.py`).
- `document-edi2/generation/`: The "Intelligence Hub". Contains LLM wrappers, graph logic (`relationship_builder.py`, `mindmap_generator.py`), and audio/video logic (`kokoro_tts.py`, `video_script_generator.py`).
- `document-edi2/workers/`: The "Scale Layer". Celery app and task definitions for heavy-lift processing.
- `document-edi2/frontend/`: The "Experience Layer". React-based UI for the knowledge navigator.
- `document-edi2/chat_db.py`: The "Memory Layer". Manages long-term session and user data.

---

## 19. API Architecture
- **Ingestion APIs**: `/upload` and `/upload-async` (Multimodal pipeline entry).
- **Retrieval APIs**: `/ask` (Hybrid RAG), `/analyze-page` (Gemini Vision), `/ask-region` (Visual grounding).
- **Graph APIs**: `/api/graph/generate` (Async trigger), `/api/graph/focused` (Semantic subgraph).
- **Educational APIs**: `/api/topic/insight` (Teacher Mode), `/generate-video-script` (Scripting).
- **Memory APIs**: `/sessions`, `/sessions/{id}` (Conversation state).

---

## 20. Final Technical Summary
CogniDocs represents a paradigm shift in document interaction by treating a PDF not as a file, but as a **Knowledge Graph**. By integrating multimodal retrieval, semantic relationship mapping, and automated educational synthesis, it bridges the gap between "information retrieval" and "actual learning." The system is engineered for enterprise scalability, utilizing an asynchronous worker architecture and a hybrid embedding strategy, making it a robust foundation for the next generation of AI-driven educational operating systems.
