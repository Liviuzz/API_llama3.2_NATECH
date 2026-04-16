from fastapi import FastAPI, Depends, HTTPException, Header
from pydantic import BaseModel
import os 
from dotenv import load_dotenv
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever


load_dotenv()

VALID_API_KEY = os.getenv("API_KEY")

app = FastAPI()

model = OllamaLLM(model="llama3.2")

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

@app.post("/generate")
async def generate(request: QuestionRequest, api_key: str = Depends(verify_api_key)):
    try:
        contents = retriever.invoke(request.question)
        result = chain.invoke({"contents": contents, "question": request.question})
        return {"response": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))