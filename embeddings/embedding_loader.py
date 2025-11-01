from langchain_community.embeddings import HuggingFaceEmbeddings

def load_embeddings_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(model_name=model_name)


