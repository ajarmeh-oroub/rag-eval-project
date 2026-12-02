import asyncio
import csv
import inspect
import os
import time

import google.generativeai as genai
from dotenv import load_dotenv
from google import genai as google_genai
from ragas import EvaluationDataset, SingleTurnSample
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from rag_eval_project.chatbot import ChatBot
from rag_eval_project.chunker import chunk_documents, load_documents
from rag_eval_project.embedder import Embedder
from rag_eval_project.vector_store import VectorStore

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

docs= load_documents()
chunks = chunk_documents(docs)

embedder = Embedder()
embeddings = embedder.embed(chunks)

vectore_store = VectorStore()
vectore_store.store(chunks , embeddings)

chatbot = ChatBot( embedder , vectore_store , api_key)

genai.configure(api_key=api_key)
judge_client = google_genai.Client(api_key=api_key)
judge_llm = llm_factory("gemini-3.5-flash-lite", provider="google", client=judge_client)
judge_embeddings = embedding_factory("google", model="gemini-embedding-001")

with open('./data/testset.csv', mode='r', encoding='utf-8') as file:
    reader = csv.DictReader(file)
    testset= list(reader)

results = []
for test in testset:
    answer = chatbot.answer(test["question"])
    results.append({
        "user_input": test["question"],
        "response": answer["answer"],
        "retrieved_contexts": answer["context"],
        "reference": test["answer"]
    })
    time.sleep(5)

samples = [SingleTurnSample(**item) for item in results]
eval_dataset = EvaluationDataset(samples=samples)

metrics = [
    Faithfulness(llm=judge_llm),
    AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
    ContextPrecisionWithReference(llm=judge_llm),
    ContextRecall(llm=judge_llm),
]



async def score_one(metric, inputs, max_retries=5, wait_seconds=60):
    for attempt in range(max_retries):
        try:
            return await metric.ascore(**inputs)
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e) and attempt < max_retries - 1:
                await asyncio.sleep(wait_seconds)
            else:
                raise

async def score_all():
    rows = []
    for sample in eval_dataset.samples:
        row = {"question": sample.user_input}
        for metric in metrics:
            wanted = inspect.signature(metric.ascore).parameters
            inputs = {name: getattr(sample, name) for name in wanted}
            result = await score_one(metric, inputs)
            row[metric.name] = result.value
            await asyncio.sleep(10)
        rows.append(row)
    return rows

scored_results = asyncio.run(score_all())
fieldnames = list(scored_results[0].keys())

with open('./results/evaluation_results.csv', mode='w', newline='', encoding='utf-8') as file:
         writer = csv.DictWriter(file, fieldnames=fieldnames)
    
         writer.writeheader()

         writer.writerows(scored_results)
