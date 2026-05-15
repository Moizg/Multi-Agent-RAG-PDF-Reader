import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# SERVER SETUP & SCHEMAS (Data Contracts)
app = FastAPI(
    title="Agentic RAG Engine API",
    description="A self-correcting RAG API powered by local Llama 3.",
    version="1.0.0"
)

# What the API expects to receive from the user
class QueryRequest(BaseModel):
    question: str

# What the API promises to return to the user
class QueryResponse(BaseModel):
    answer: str
    status: str
    attempts: int

# AI MODEL & DATABASE INITIALIZATION
# We load these globally so they stay in memory between API calls
print("Starting AI Engine... Loading Database.")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = Chroma(persist_directory="./local_chroma_db", embedding_function=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

print("Loading LLM Agents...")
ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
llm = ChatOllama(base_url=ollama_url, model="llama3", temperature=0)

# Generator Setup
gen_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a strict research assistant. Your goal is to answer the user's question using ONLY the provided Context. \nRULES: \n1. If the answer is not contained within the Context, state clearly that you do not have enough information. \n2. Do not use any outside knowledge. \n3. Keep your answer concise.\nContext:\n{context}"),
    ("human", "{question}"),
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

generator_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | gen_prompt
    | llm
    | StrOutputParser()
)

# Validator Setup
val_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a factual consistency judge. 
GIVEN: 
1. Context (The only source of truth) 
2. Assistant's Answer (The draft to check) 
TASK: 
Determine if the Assistant's Answer is faithful to the Context. 
CRITICAL RULES: 
1. If the Assistant says "I don't know" or "The context does not mention this", and the information is indeed missing from the Context, this is a PASS. 
2. If the Assistant provides an answer that is NOT in the Context, this is a FAIL. 
3. If the Assistant brings in outside knowledge this is a FAIL. 
4. If the Assistant provides an answer that is IN the Context, this is a PASS. 
Result: [PASS or FAIL] 
Reason: [Briefly explain why. If the Assistant correctly refused to answer, note that.]"""),
    ("human", "Context: {context}\n\nAssistant's Answer: {answer}"),
])
validator_chain = val_prompt | llm | StrOutputParser()

# CORE LOGIC (The Orchestrator Loop)
def run_rag_pipeline(question: str, max_retries: int = 3):
    attempts = 0
    feedback = ""

    while attempts < max_retries:
        # 1. Prepare the input string
        # If we have feedback, we merge it into a single string for the generator
        if feedback:
            current_query = f"Question: {question}\n\nFeedback from Judge: {feedback}. Please fix the answer based on the context."
        else:
            current_query = question

        print(f"--- Attempt {attempts + 1} ---")
        
        # 2. Run the Generator
        # The chain handles retrieval automatically using the current_query string
        draft_answer = generator_chain.invoke(current_query)

        # 3. Retrieve context separately for the Validator
        # (We need the raw context text to show the Judge)
        docs = retriever.invoke(question)
        context_text = format_docs(docs)

        # 4. Validate
        validation_output = validator_chain.invoke({
            "context": context_text, 
            "answer": draft_answer
        })
        
        print(f"Judge said: {validation_output}")

        if "PASS" in validation_output.upper():
            return draft_answer, "SUCCESS", attempts + 1
        
        # Extract feedback and try again
        feedback = validation_output.split("Reason:")[-1].strip()
        attempts += 1

    return draft_answer, "FAILED_VALIDATION", attempts

# API ENDPOINTS
@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Takes a question, retrieves context, and runs the Generator/Validator loop.
    """
    try:
        answer, status, attempts = run_rag_pipeline(request.question)
        return QueryResponse(answer=answer, status=status, attempts=attempts)
    except Exception as e:
        # Prevents the server from crashing if something goes wrong
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)