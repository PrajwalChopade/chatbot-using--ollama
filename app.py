# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from my_chatbot import build_chatbot, ask_question

# ✅ Build chatbot once (PDF path fixed)
qa = build_chatbot("mlschool.pdf")

app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(query: Query):
    print("Server is running")
    answer = ask_question(qa, query.question)
    return {"question": query.question, "answer": answer}
