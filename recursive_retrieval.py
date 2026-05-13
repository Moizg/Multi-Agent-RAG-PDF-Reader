from langchain_community.document_loaders import PyPDFLoader
print("PDF Loader Loaded")
from langchain_text_splitters import RecursiveCharacterTextSplitter
print("Text Splitter Loaded")
from langchain_huggingface import HuggingFaceEmbeddings
print("Embeddings Model Loaded")
from langchain_chroma import Chroma
print("Chroma Loaded")

print("Loading PDF...")
loader = PyPDFLoader("CS Book.pdf")
pages = loader.load()

print(f"Loaded {len(pages)} pages. Splitting text...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=100 
)
chunks = text_splitter.split_documents(pages)

print(f"Creating Local Embeddings (this may take a minute)...")
local_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("Building Local Vector Database...")
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=local_embeddings,
    persist_directory="./local_chroma_db"
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

print("Phase 1 Complete! Local system is ready.")