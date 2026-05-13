from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.stores import InMemoryStore

loader = PyPDFLoader("CS Book.pdf")
pages = loader.load()

# Parent chunks: Provide the context (the "Big" chunk)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
# Child chunks: Provide the search accuracy (the "Small" chunk)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

# The VectorStore stores the Child chunks (searchable)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    collection_name="split_parents", 
    embedding_function=embeddings,
    persist_directory="./local_context_chroma_db"
)

# The DocStore stores the Parent chunks (the context)
store = InMemoryStore() 

# 4. Initialize the Parent Document Retriever
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

print("Adding documents to retriever (this creates parents and children)...")
# This automatically splits the pages into parents, then parents into children
retriever.add_documents(pages)

print("Context-Enriched Retriever is ready.")

query = "How do you change a table into 3NF?"
retrieved_docs = retriever.invoke(query)
print(f"Retrieved {len(retrieved_docs)} large context chunks.")

