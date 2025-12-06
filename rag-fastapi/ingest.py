import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DATA_PATH = "data/docs.txt"
CHROMA_DIR = "chroma_db"


def ingest():
    print("Loading documents...")
    loader = TextLoader(DATA_PATH, encoding="utf-8")
    docs = loader.load()
    print(f"Loaded {len(docs)} document(s).")

    print("Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    print("Creating embeddings using all-MiniLM-L6-v2...")
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("Building Chroma vector database...")
    os.makedirs(CHROMA_DIR, exist_ok=True)
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=CHROMA_DIR
    )

    print(f"Successfully ingested {len(chunks)} chunks into {CHROMA_DIR}")


if __name__ == "__main__":
    ingest()

