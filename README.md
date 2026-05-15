# Multi-Agent RAG PDF Reader

An containerized Retrieval-Augmented Generation (RAG) system that allows you to "chat" with large PDF documents locally without hallucinations.

This project uses a multi-agent architecture (a Generator and a Validator) to ensure that the AI only answers based on the provided document context. If the model attempts to hallucinate or use outside knowledge, the Validator agent catches it and forces a self-correction loop.

---

# Architecture

- **Vector Database:** Uses a Recursive Chunking Strategy to create vectors using a local HuggingFace embedding model, stored persistently in ChromaDB.
- **The Generator Agent:** Powered by local Llama 3. Drafts answers based *strictly* on the retrieved chunks.
- **The Validator Agent:** A secondary Llama 3 instance acting as a "Judge." It reviews the generated draft against the original text and outputs `PASS` or `FAIL`.
- **Backend:** REST API built with FastAPI.
- **Frontend:** Interactive chat UI built with Streamlit.
- **Infrastructure:** Fully containerized using Docker Compose.

---

# Technologies Used

- **LLM:** Llama 3 (via Ollama)
- **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
- **Framework:** LangChain
- **Database:** ChromaDB
- **API:** FastAPI & Uvicorn
- **Frontend:** Streamlit
- **Deployment:** Docker & Docker Compose

---

# How to Run Locally

## Prerequisites

1. **Docker Desktop** installed and running on your machine.
2. **Python 3.10+** installed on your host machine (for the frontend).
3. A PDF document you want to query (rename it to `your_document.pdf` or update the ingestion script).

---

## Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/your-repo-name.git
cd your-repo-name
```

---

## Step 2: Start the Backend Services

Make sure Docker Desktop is open, then run:

```bash
docker compose up --build -d
```

This will spin up the FastAPI server and the Ollama container in the background.

---

## Step 3: Download the Llama 3 Model

Since the Ollama container is completely local, you need to pull the Llama 3 model into it on the first run.

Find the exact name of your Ollama container by running:

```bash
docker ps
```

It will likely be something like:

```bash
yourfolder-ollama-1
```

Then run:

```bash
docker exec -it <YOUR_OLLAMA_CONTAINER_NAME> ollama run llama3
```

Wait for the download to reach 100%.

Once you see the `>>>` prompt, type:

```bash
/bye
```

and hit Enter to exit.

---

## Step 4: Run the Frontend UI

Open a new terminal window in the project directory, install the frontend requirements, and launch Streamlit:

```bash
pip install streamlit requests
streamlit run frontend.py
```

---

## Step 5: Chat!

Streamlit will automatically open a browser window at:

```text
http://localhost:8501
```

Type your questions, and watch the multi-agent system retrieve, generate, validate, and correct its answers in real-time!

---

# Stopping the Application

To shut down the backend servers, run:

```bash
docker compose down
```

---

# Notes

Your vector database and downloaded Llama 3 model are safely stored in Docker volumes, so you won't lose your data or have to re-download the model next time.