# 🚀 Enterprise RAG Orchestrator

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-Integration-orange?style=for-the-badge&logo=chainlink)
![Groq](https://img.shields.io/badge/Groq-Llama3-purple?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-green?style=for-the-badge)

This project is a professional implementation of a **RAG (Retrieval-Augmented Generation)** orchestrator designed for enterprise environments. It allows users to interact with internal policy documents (or any knowledge base) through an intelligent chat interface that maintains conversation context.

The system uses **Llama 3 (via Groq)** for ultra-fast inference and **ChromaDB** for semantic information retrieval.

## ✨ Key Features

*   **⚡ High-Speed Inference**: Integration with Groq API for near-instant responses using Llama 3 models.
*   **🧠 Conversational Memory**: The system remembers the context of the latest interactions to allow for natural follow-up questions (e.g., "And how long does that last?" after asking about a leave of absence).
*   **🔍 History Aware Retriever**: Implements a retriever that reformulates user questions based on chat history before searching the vector database, ensuring much more accurate document retrieval.
*   **💾 Smart Load**: Automated hashing system. On startup, it checks if the knowledge file (`data/knowledge.txt`) has changed.
    *   *No changes*: Loads the existing vector database in milliseconds.
    *   *With changes*: Automatically re-indexes only when necessary.
*   **🏗️ Modular Architecture**: Code organized following clean design principles, separating RAG logic, chain building, and configuration.

## 🛠️ Architecture

The information flow follows a standard RAG architecture powered by LangChain:

```mermaid
graph TD
    User([👤 User]) -->|Question| Router{Has Context?}
    Router -- No --> DirectSearch[🔎 Direct Search]
    Router -- Yes --> Reformulation[🔄 Question Reformulator]
    Reformulation --> DirectSearch
    DirectSearch --> VectorDB[(🗄️ ChromaDB)]
    VectorDB -->|Relevant Docs| LLM[🤖 Llama 3 (Groq)]
    LLM -->|Generated Answer| User
    
    subgraph "Smart Loading System"
    CheckHash{File Changed?} -- Yes --> Reindex[📝 Re-index & Save VectorStore]
    CheckHash -- No --> Load[⚡ Load Existing VectorStore]
    end
```

## 🚀 Installation & Setup

### Prerequisites

*   Python 3.10 or higher
*   A [Groq](https://console.groq.com/) API Key

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd ragOrchestrator
```

### Step 2: Create virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Environment Configuration

Create a `.env` file in the project root based on the example or simply add your key:

```env
GROQ_API_KEY=gsk_...your_key_here...
```

## 📖 Usage

1.  **Prepare Knowledge**: Place the text you want the AI to learn in the `data/knowledge.txt` file. By default, the system will look for this file to generate its embeddings.
2.  **Run the Application**:

```bash
python main.py
```

3.  **Interact**: The system will start in console mode. You can ask natural questions about the content of your `knowledge.txt` file. Type `exit` or `quit` to finish.

## 📂 Project Structure

```
ragOrchestrator/
├── core/
│   ├── chains.py      # LangChain chain construction (RAG + History)
│   └── rag_logic.py   # Logic for ChromaDB, Embeddings, and Smart Loading
├── data/
│   └── knowledge.txt  # Source knowledge file
├── chroma_db/         # Vector database persistence
├── config.py          # Configuration and env var management
├── main.py            # CLI application entry point
├── .gitignore
└── requirements.txt
```

## 🧠 Technologies Used

*   **LangChain**: LLM orchestration framework.
*   **Groq Cloud**: Inference provider for Llama 3.70b.
*   **HuggingFace Embeddings**: `all-MiniLM-L6-v2` model for efficient local vectorization.
*   **ChromaDB**: Lightweight and efficient vector database.
*   **Python**: Core language.
