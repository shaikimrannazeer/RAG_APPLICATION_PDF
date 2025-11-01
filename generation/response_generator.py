from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def create_retrieval_qa_chain(vectorstore):
    llm = OpenAI(api_key = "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")
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
        You are a helpful AI assistant. Use the following context to answer the question at the end.
        
        Context: {context}
        
        Question: {question}
        
        Answer:""",
    )
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever(), chain_type="stuff", chain_type_kwargs={"prompt":prompt})
    return qa_chain



def generate_response(qa_chain, question: str):
    response = qa_chain.run(question)
    return response


if __name__ == "__main__":
    from ingestion.data_ingestion import ingest_data

    # Ingest data and create vectorstore
    vectorstore = ingest_data(r"C:\Users\shaik\Downloads\fs_oct_genai\data_loader\pdfs")
    
    # Create Retrieval QA Chain
    qa_chain = create_retrieval_qa_chain(vectorstore)
    
    # Example question
    question = "What are the key skills mentioned in the resume?"
    
    # Generate response
    answer = generate_response(qa_chain, question)
    print("Answer:", answer)