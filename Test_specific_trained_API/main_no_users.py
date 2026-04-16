from fastapi import FastAPI, Depends, HTTPException, Header, UploadFile, File
from pydantic import BaseModel
import os 
from dotenv import load_dotenv
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
from faster_whisper import WhisperModel
import shutil
import tempfile


load_dotenv()

VALID_API_KEY = os.getenv("API_KEY")

app = FastAPI()

model = OllamaLLM(model="llama3.2")

stt_model = WhisperModel("small", device="cuda", compute_type="int8_float16")

template = """
You are an expert in answering questions about Natech risk management and Resilience of High-TECH industries and Critical infrastructures across Europe

Here are some relevant contents: {contents}

Here is the question to answer: {question}
"""

prompt_template = ChatPromptTemplate.from_template(template)
chain = prompt_template | model

class QuestionRequest(BaseModel):
    question: str

def verify_api_key(x_api_key: str = Header(None)):
    if x_api_key is None or x_api_key != VALID_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

@app.post("/speech-to-text")
async def speech_to_text(file: UploadFile = File(...), api_key: str = Depends(verify_api_key)):
    try:
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Cambia device="cuda" in device="cpu" e togli float16 (che è solo per GPU)
        stt_model = WhisperModel("small", device="cpu", compute_type="int8")
        segments, info = stt_model.transcribe(temp_path, beam_size=5, language="en")
        full_text = " ".join([segment.text for segment in segments]).strip()
        
        os.remove(temp_path)
        return {"text": full_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate")
async def generate(request: QuestionRequest, api_key: str = Depends(verify_api_key)):
    try:
        contents = retriever.invoke(request.question)
        result = chain.invoke({"contents": contents, "question": request.question})
        return {"response": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))