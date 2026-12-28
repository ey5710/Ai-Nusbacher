from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
import os
import truststore
from pydantic import BaseModel
from typing import Optional
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

truststore.inject_into_ssl()


app = FastAPI()
load_dotenv()
MODEL = os.getenv("OPENAI_MODEL")
client = OpenAI()

vectorstore = Chroma(
    persist_directory="./chroma_db",
    collection_name="rag_docs",
    embedding_function=OpenAIEmbeddings(),
)



print(f"Chunks in DB: {len(vectorstore.get()['ids'])}")

@app.get("/")
async def root():
    return {"hello": "my first FastApi"}


rag_role = (
    "Answer ONLY based on the context provided. "
    "Do not use any prior or general knowledge. "
    "If the context does not contain the answer, say that the information "
    "does not appear in the documents. Never invent information. "
    "Reply in the same language as the question."
)


@app.get("/ask")
def ask(question: str):
    print(f"\n=== Question: {question} ===")

    docs = vectorstore.similarity_search(question, k=3)

    for i, doc in enumerate(docs, 1):
        print(f"\n--- Chunk {i}: {doc.metadata['file_name']}, page {doc.metadata['page']} ---")
        print(doc.page_content)

        context = "\n\n".join(doc.page_content for doc in docs)

    response = client.responses.create(
        model=MODEL,
        input=[
            {"role": "developer", "content": rag_role},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
    )

    return {
        "answer": response.output_text,
        "sources": [doc.metadata for doc in docs]
    }


quiz_role = "You are a quiz generator. You will be given a topic and a difficulty level. Reply with exactly one practice question about the topic, at that difficulty level, in the same language as the topic. Do not include the answer."


@app.get("/question")
async def question(topic: str, level: str = "medium"):
    response = client.responses.create(
        model=MODEL,
        input=[
            {"role": "developer", "content": quiz_role},
            {"role": "user", "content": f"Topic: {topic}. Difficulty: {level}"}
        ]
    )
    return {"question": response.output_text}

evaluator_role = "You are a strict but fair evaluator. You will be given a question and a user's answer. Give a score from 0 to 100, a short verdict explaining the score, and the correct answer. Reply in the same language as the question."


class Answer(BaseModel):
    question: str
    answer: str


class Eval(BaseModel):
    score: int
    verdict: str
    correct_answer: Optional[str]


@app.post("/evaluate")
async def evaluate(body: Answer) -> Eval:
    response = client.responses.parse(
        model=MODEL,
        input=[
            {"role": "developer", "content": evaluator_role},
            {"role": "user", "content": f"Question: {body.question}\nUser answer: {body.answer}"}
        ],
        text_format=Eval
    )
    result = response.output_parsed
    if result.score >= 80:
        result.correct_answer = None
    return result