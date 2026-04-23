from fastapi import FastAPI, Depnds, HTTPException, Header
import ollama
import os 
from dotenv import load_dotenv

load_dotenv()

API_KEYS = {os.getenv("API_KEY")}

app = FastAPI()

def verify_api_key(x_api_key: str =Header(None)):
    credits = API_KEYS.get(x_api_key, 0)
    if credits is None or credits <= 0: 
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

@app.post("/generate")
def generate(prompt: str, x_api_key: str = Depends(verify_api_key)):
    response = ollama.chat(model="llama3.2", messages=[{"role": "user", "content": prompt}])
    return {"response": response["message"]["content"]}
