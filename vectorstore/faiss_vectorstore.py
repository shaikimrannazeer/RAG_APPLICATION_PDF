# from langchain_community.vectorstores import FAISS

# def create_faiss_vectorstore(chunks, embedding_model):
#     vectorstore = FAISS.from_documents(chunks, embedding_model)
#     return vectorstore

from langchain_community.vectorstores import FAISS

def create_faiss_vectorstore(chunks, embedding_model):
    if not chunks:
        raise ValueError("No chunks provided to FAISS.")
    
    test_embed = embedding_model.embed_query("test")
    if not test_embed:
        raise ValueError("Embedding model returned empty output. Check initialization.")
    
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    return vectorstore