import google.generativeai as genai


class ChatBot:
    def __init__(self, embedder, vector_store, api_key):
        self.embedder = embedder
        self.vector_store = vector_store
        self.api_key = api_key
        genai.configure(api_key= self.api_key)
        self.model = genai.GenerativeModel("gemini-flash-lite-latest")

    def answer(self, question):
     embedded_question = self.embedder.embed_one(question)
     context = self.vector_store.search(embedded_question)
     prompt = f"Answer the question using only the following context. If the context doesn't contain the answer, say you don't know.\n\nContext:\n{"\n\n".join(context)}\n\nQuestion: {question}\nAnswer:"
    
     response = self.model.generate_content(prompt)
     answer_text = response.text

     return {"answer": answer_text, "context": context}