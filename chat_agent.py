import os

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
# Disable oneDNN custom operations warning
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Make sure the persist_directory matches what you used in Phase 1
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("Loading the Vector Database...")
vector_store = Chroma(
    persist_directory="./local_chroma_db", 
    embedding_function=embeddings
)

# Create the retriever (standard or context-enriched)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# 2. SETUP THE GENERATOR AGENT
llm = ChatOllama(model="llama3", temperature=0)

system_prompt = """
You are a strict research assistant. Your goal is to answer the user's question using ONLY the provided Context. 

RULES:
1. If the answer is not contained within the Context, state clearly that you do not have enough information.
2. Do not use any outside knowledge.
3. Keep your answer concise.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{question}"),
])

validator_system_prompt = """
You are a factual consistency judge. 

GIVEN:
1. Context (The only source of truth)
2. Assistant's Answer (The draft to check)

TASK:
Determine if the Assistant's Answer is faithful to the Context.

CRITICAL RULES:
1. If the Assistant says "I don't know" or "The context does not mention this," and the information is indeed missing from the Context, this is a PASS.
2. If the Assistant provides an answer that is NOT in the Context, this is a FAIL.
3. If the Assistant brings in outside knowledge this is a FAIL.
4. If the Assistant provides an answer that is IN in the Context, this is a PASS.

Result: [PASS or FAIL]
Reason: [Briefly explain why. If the Assistant correctly refused to answer, note that.]
"""

validator_prompt = ChatPromptTemplate.from_messages([
    ("system", validator_system_prompt),
    ("human", "Context: {context}\n\nAssistant's Answer: {answer}"),
])

# 3. THE GENERATOR FUNCTION
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# This is our Generator Chain
generator_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Create the Validator Chain
validator_chain = validator_prompt | llm | StrOutputParser()

def run_rag_pipeline(question, max_retries=3):
    # 1. Retrieve Context once (no need to re-retrieve in the loop)
    docs = retriever.invoke(question)
    context_text = format_docs(docs)
    
    attempts = 0
    feedback = "" # This will hold the "Reason" if the judge fails the draft

    while attempts < max_retries:
        print(f"\n--- Attempt {attempts + 1} ---")
        
        # 2. Generate Draft 
        # If we have feedback from a previous fail, we include it in the prompt
        if feedback:
            retry_prompt = f"Your previous answer was rejected. Feedback: {feedback}. Please try again."
            draft_answer = generator_chain.invoke({"question": f"{question}\n\n{retry_prompt}", "context": context_text})
        else:
            draft_answer = generator_chain.invoke(question)

        # 3. Validate
        validation_output = validator_chain.invoke({
            "context": context_text,
            "answer": draft_answer
        })
        
        print(f"[JUDGE]: {validation_output}")

        # Check for PASS
        if "PASS" in validation_output.upper():
            return draft_answer, "SUCCESS", attempts + 1
        
        # If FAIL, extract the reason and loop again
        feedback = validation_output.split("Reason:")[-1].strip()
        attempts += 1

    return draft_answer, "FAILED_VALIDATION", attempts

# --- EXECUTION ---
if __name__ == "__main__":
    query = input("Ask a question about your PDF: ")
    answer, status, total_attempts = run_rag_pipeline(query)

    print(f"\n[STATUS]: {status} after {total_attempts} attempts")
    print(f"[FINAL ANSWER]: {answer}")