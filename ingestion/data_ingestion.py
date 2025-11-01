
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader.load_data import load_pdfs_from_directory
from chunking.chunking_file import chunk_text  
from embeddings.embedding_loader import load_embeddings_model
from vectorstore.faiss_vectorstore import create_faiss_vectorstore


def ingest_data(directory_path: str, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    # Load PDFs from the specified directory
    extracted_info = load_pdfs_from_directory(r"C:\Users\shaik\Downloads\fs_oct_genai\data_loader\pdfs")
    
    # Chunk the extracted text
    chunks = chunk_text(extracted_info)
    
    # Load the embeddings model
    embedding_model = load_embeddings_model(model_name)
    
    # Create the FAISS vectorstore
    vectorstore = create_faiss_vectorstore(chunks, embedding_model)
    
    return vectorstore


if __name__ == "__main__":
    vectorstore = ingest_data("C:\\Users\\shaik\\Downloads\\fs_oct_genai\\data_loader\\pdfs\\Shaik Imran Nazeer DS Resume U.pdf")
    print("Data ingestion completed. Vectorstore created.")