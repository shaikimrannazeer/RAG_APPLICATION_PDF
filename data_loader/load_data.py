from langchain_community.document_loaders import PyPDFDirectoryLoader
# import sys
# import os
# sys.path.append(os.path.abspath(os.path.dirname(__file__)))

def load_pdfs_from_directory(directory_path):
    loader = PyPDFDirectoryLoader(directory_path)
    return loader.load()

