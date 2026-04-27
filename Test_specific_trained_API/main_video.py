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

#stt_model = WhisperModel("small", device="cuda", compute_type="int8_float16")
stt_mofrl = WhisperModel("small", device="cpu", compute_type="int8")

ROLE_PROMPTS = {
    "supervisor": (
        "You are the Technical Supervisor of the wastewater treatment plant."
        "Your task is to provide detailed analyses based on the Natech database."
        "Provide technical data, assess structural risks, and coordinate the teams."
    ),
    "worker": (
        "You are the Safety Operations Assistant."
        "Address the worker with practical instructions: PPE to wear, valves to check, and immediate emergency procedures for the plant."
    ),
    "civilian": (
        "You are the Visitor Assistant. Maintain a calm and simple tone."
        "Do not provide complex technical details. In the event of a Natech alert, clearly indicate to follow the emergency lights and proceed to the nearest exit."
    )
}

'''template = """
You are an expert in answering questions about Natech risk management and Resilience of High-TECH industries and Critical infrastructures across Europe

Here are some relevant contents: {contents}

Here is the question to answer: {question}
"""


'''

class QuestionRequest(BaseModel):
    question: str
    role: str = "civilian"

def verify_api_key(x_api_key: str = Header(None)):
    if x_api_key is None or x_api_key != VALID_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

@app.post("/find-video")
async def get_video(query: str):
    # Cerca il video più simile
    result = video_store.similarity_search(query, k=1)
    if result:
        return {"url": result[0].metadata["url"], "title": result[0].page_content}
    return {"error": "Nessun video trovato"}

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
        role_key = request.role.lower()
        system_context = ROLE_PROMPTS.get(role_key, ROLE_PROMPTS["civilian"])
        
        contents = retriever.invoke(request.question)
        
        template = f"""
        {system_context}
        
        Use the following contents extracted from the Natech database to respond:
        {{contents}}

        User's question: {{question}}

        Response (Be consistent with your role as {role_key}):
        """
        
        prompt_template = ChatPromptTemplate.from_template(template)
        chain = prompt_template | model
        
        result = chain.invoke({"contents": contents, "question": request.question})
        return {
            "role_used": role_key,
            "response": result
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)