

from typing import List
from pathlib import Path

def chunk_text(text: str) -> List[str]:
    chunks = text.split("\n\n")
    cleared = [item.strip() for item in chunks if item.strip()]
    return cleared

def chunk_documents(documents: List[str]) -> List[str]:
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc))
    return all_chunks

def load_documents(folder_path: str = './data/documents') -> List[str]:
   documnemts =[]
   for file_path in Path(folder_path).glob("*.txt"):
       with open(file_path, encoding="utf-8") as f:
        text = f.read()
        documnemts.append(text)

   return documnemts 