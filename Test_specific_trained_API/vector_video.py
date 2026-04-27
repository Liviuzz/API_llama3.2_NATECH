# --- IMPORTS ---
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd 

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# ==========================================
# 1. GESTIONE DOCUMENTI (TESTI)
# ==========================================
db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    df = pd.read_csv("Database_Natech.csv")
    documents = []
    ids = []
    for i, row in df.iterrows(): 
        documents.append(Document(
            page_content=row["Content"],
            metadata={"chapter": row["Chapter"], "title": row["Title"]},
            id=str(i)
        ))
        ids.append(str(i))
    
    # Crea e aggiunge i documenti
    vector_store = Chroma.from_documents(
        documents=documents, 
        embedding=embeddings, 
        persist_directory=db_location, 
        collection_name="Natech_risk_management"
    )
else:
    # Carica semplicemente il DB esistente
    vector_store = Chroma(
        collection_name="Natech_risk_management", 
        persist_directory=db_location, 
        embedding_function=embeddings
    )

retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# ==========================================
# 2. GESTIONE VIDEO
# ==========================================
video_db_path = "./chroma_video_db"

if not os.path.exists(video_db_path):
    print("Creazione database video...")
    df_video = pd.read_csv("video_tutorials.csv")
    v_docs = [Document(page_content=r["title"], metadata={"url": r["url"]}, id=f"v_{i}") 
              for i, r in df_video.iterrows()]
    
    video_store = Chroma.from_documents(
        documents=v_docs, 
        embedding=embeddings, 
        persist_directory=video_db_path, 
        collection_name="Natech_videos"
    )
else:
    print("Caricamento database video esistente...")
    video_store = Chroma(
        collection_name="Natech_videos", 
        persist_directory=video_db_path, 
        embedding_function=embeddings
    )






'''#this is a vector database hosted locally using something called ChromaDB
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd 

df = pd.read_csv("Database_Natech.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    
    for i, row in df.iterrows(): 
        document = Document(
            page_content=row["Content"],
            metadata={"chapter": row["Chapter"], "title": row["Title"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)
        
vector_store = Chroma(
    collection_name = "Natech_risk_management",
    persist_directory = db_location, 
    embedding_function= embeddings
)

video_store = Chroma(
    collection_name="Natech_videos",
    persist_directory="./chroma_video_db", # Cartella separata per non mischiare i dati
    embedding_function=embeddings
)
-----------------------------------------------------------------------------------
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

retriever = vector_store.as_retriever(
    search_kwargs= {"k": 2}
)
-----------------------------------------------------------------------------------
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

retriever = vector_store.as_retriever(search_kwargs={"k": 2})

video_db_path = "./chroma_video_db"
if not os.path.exists(video_db_path):
    df_video = pd.read_csv("video_tutorials.csv")
    v_docs = [Document(page_content=r["title"], metadata={"url": r["url"]}, id=f"v_{i}") 
              for i, r in df_video.iterrows()]
    
    video_store = Chroma.from_documents(
        documents=v_docs, 
        embedding=embeddings, 
        persist_directory=video_db_path, 
        collection_name="Natech_videos"
    )
else:
    video_store = Chroma(
        collection_name="Natech_videos", 
        persist_directory=video_db_path, 
        embedding_function=embeddings
    )
'''


'''if not os.path.exists("./chroma_video_db"):
    df_video = pd.read_csv("video_tutorials.csv")
    video_docs = []
    video_ids = []
    
    for i, row in df_video.iterrows():
        doc = Document(
            page_content=row["title"], # L'IA cercherà in base al titolo
            metadata={"url": row["url"]}, # L'URL viene salvato qui
            id=f"vid_{i}"
        )
        video_docs.append(doc)
        video_ids.append(f"vid_{i}")
    
    video_store.add_documents(documents=video_docs, ids=video_ids)'''