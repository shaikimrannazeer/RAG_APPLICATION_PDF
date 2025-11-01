# Smart QA Assistant

Smart QA Assistant is an interactive Streamlit web application built using LangChain and OpenAI.  
It allows users to upload PDF documents, ask questions, and get context-based answers from the files.

---

## Project Setup Steps

python -m venv fsproject # this is to create the environment 

./fsproject/Scripts/activate # this is to activate the environment

# clear # to clear the terminal

At first, we created a main project folder named **FS_OCT_GENAI**.  
Then we created a virtual environment named **fsproject** and activated it.  
After that, we created two files: **README.md** and **requirements.txt**.  

Next, we created a folder named **loaddata**.  
Inside this folder, we added:
- **pdf** folder  
- **__init__.py**  
- **load_data.py** (used to load the file)

Then we created a folder named **chunking** and added:
- **chunkingfile.py**

Next, we created a folder named **embeddings** and added:
- **__init__.py**  
- **embeddingloader.py**

After that, we created a folder named **vectorstore** and added:
- **faissvectore.py**

Then we created a folder named **ingestion** and added:
- **dataingestion.py**

We also created a folder named **generation** and added:
- **responsegenerator.py**

Finally, we created the Streamlit application file:
- **app.py**

---

## Technologies Used

- Python  
- Streamlit  
- LangChain  
- OpenAI  
- FAISS (Vector Store)  
- dotenv, tempfile, os

---

## How It Works

1. Upload one or more PDF files.  
2. The system loads and chunks the documents.  
3. Embeddings are created and stored in the vector database.  
4. When a user asks a question, it retrieves the relevant chunks.  
5. OpenAI generates an accurate, context-based answer.

---

## Developer

**Developed by:** Shaik Imran Nazeer  
**GitHub:** [https://github.com/shaikimrannazeer](https://github.com/shaikimrannazeer)  
**LinkedIn:** [https://linkedin.com/in/shaikimrannazeer7](https://linkedin.com/in/shaikimrannazeer7)





 