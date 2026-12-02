import csv
import time
from typing import List

import google.generativeai as genai


class GenerateTestSet:
    def __init__(self, api_key):
         self.api_key = api_key
         genai.configure(api_key= self.api_key)
         self.model = genai.GenerativeModel("gemini-flash-lite-latest")

    def generate_qa_for_chunk(self, chunk: str) -> dict:
     prompt = (
        "Based on the following passage, write ONE question that can be answered "
        "using only this passage, and provide the answer. "
        "Respond in exactly this format:\n"
        "Question: <question>\n"
        "Answer: <answer>\n\n"
        f"Passage:\n{chunk}"
     )
     response = self.model.generate_content(prompt)
     text = response.text

     question = ""
     answer = ""
     for line in text.splitlines():
        if line.startswith("Question:"):
            question = line.replace("Question:", "").strip()
        elif line.startswith("Answer:"):
            answer = line.replace("Answer:", "").strip()

     return {
        "question": question,
        "answer": answer,
        "reference_context": chunk,
    }

    def generate_testset(self, chunks):
      generated_testset =[]
      for chunk in chunks:
         generated_testset.append(self.generate_qa_for_chunk(chunk))
         time.sleep(15)
      return generated_testset

    def save_generated_testsets(self, generated_testset: List[dict]):
       fieldnames = ['question', 'answer', 'reference_context']
       with open('./data/testset.csv', mode='w', newline='', encoding='utf-8') as file:
         writer = csv.DictWriter(file, fieldnames=fieldnames)
    
         writer.writeheader()

         writer.writerows(generated_testset)


if __name__ == "__main__":
    import os

    from dotenv import load_dotenv
    from rag_eval_project.chunker import chunk_documents, load_documents

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    docs= load_documents()
    chunks = chunk_documents(docs)
    
    generate_test_set = GenerateTestSet(api_key)
    testesets= generate_test_set.generate_testset(chunks)
    generate_test_set.save_generated_testsets(testesets) 

    