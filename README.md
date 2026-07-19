# DocuMind AI 🧠📄

An Applied AI platform designed for precise, verifiable question-answering over complex PDF documents using Retrieval-Augmented Generation (RAG). DocuMind AI processes multi-document uploads, extracts semantic context, and generates grounded answers complete with inline evidence quotes and page-level citations to eliminate LLM hallucinations.

## 📸 Demo & Screenshots
> **Tip:** Add an animated GIF or a high-quality screenshot here showing the sidebar containing uploaded PDFs and the main chat interface displaying an answer with its page citations.
<!-- <img src="docs/assets/demo.gif" width="700" alt="DocuMind AI User Interface Demo"> -->

---

## ⚡ Features
* **Multi-PDF Upload:** Process and query across one or multiple PDF documents simultaneously.
* **Metadata-Aware Chunking:** Smart text splitting that preserves contextual boundaries along with explicit source and page-level metadata.
* **Semantic Vector Search:** High-performance vector indexing and similarity matching using FAISS.
* **Grounded Generation:** Dynamic prompt synthesis ensures responses are strictly anchored to retrieved document context.
* **Evidence & Citations:** Every response explicitly lists matching verbatim quotes and attributes them to the specific source document and page number.
* **Streamlit Interface:** A clean, intuitive dashboard built for interactive document exploration.

---

## 🛠️ Tech Stack
* **Language:** Python
* **LLM & Embeddings:** Google GenAI SDK (`google-genai`)
  * **Embedding Model:** `text-embedding-004`
  * **Generation Model:** `gemini-2.0-flash`
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Document Parsing:** PyPDF
* **Frontend UI:** Streamlit

---

## 🚀 Setup Instructions (Windows)

Follow these steps to set up and run DocuMind AI locally on your Windows environment:

1. **Clone the repository:**
   ```powershell
   git clone [https://github.com/yourusername/documind-ai-rag.git](https://github.com/yourusername/documind-ai-rag.git)
   cd documind-ai-rag```
   
Create and activate a virtual environment:

PowerShell

python -m venv .venv
.\.venv\Scripts\Activate.ps1 ```powershell

Install dependencies:

PowerShell

pip install -r requirements.txt

Environment Variables:
Create a .env file in the root directory and add your Gemini API key:

Code snippet
GEMINI_API_KEY=your_api_key_here
Run the application:

PowerShell

streamlit run app.py


## 🚧 Limitations
Vectors are stored in-memory via FAISS; the index resets when the application stops.

Context window constraints limit the number of chunks that can be passed to the LLM for highly complex, multi-document synthesis queries.

##🔮 Future Scope
Agentic Routing: Implement query classification to determine if a question requires document search or external web grounding.

Persistent Storage: Transition from in-memory FAISS to a persistent vector database to save embeddings across sessions.

Expanded File Support: Add parsing for additional formats like .docx and .csv.
