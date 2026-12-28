#!/usr/bin/env python3
"""
AskMyDocs India — Patram Innovision Hackathon submission.

Ask questions over messy Indian documents (bills, certificates, forms)
and get answers grounded ONLY in the document, with the exact source
chunk cited — or an honest "Not found in the document" instead of a guess.

Pipeline: load -> chunk (with overlap) -> TF-IDF embed -> cosine retrieve
-> grounded answer with citation + confidence threshold.

No installs, no API key:  python3 app.py
Swap TfidfEmbedder for sentence-transformers / Patram document reading
in production; the rest of the pipeline is unchanged.
"""
import math, re, os, glob
from collections import Counter

STOP = set("the a an is are was were what who when where which how much many "
           "in on of to for and or my me i do does did this that it".split())

def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

def chunk_text(text, size=40, overlap=10):
    words = text.split()
    if len(words) <= size:
        return [text.strip()] if text.strip() else []
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i+size]))
        i += size - overlap
    return chunks

class TfidfEmbedder:
    def fit(self, docs):
        df = Counter()
        for d in docs:
            df.update(set(tokens(d)))
        n = len(docs)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        return self
    def embed(self, text):
        tf = Counter(tokens(text))
        return {w: c * self.idf.get(w, 1.0) for w, c in tf.items()}

def cosine(a, b):
    if not a or not b: return 0.0
    dot = sum(a[w] * b.get(w, 0) for w in a)
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0

class DocIndex:
    def __init__(self, folder="sample_docs"):
        self.chunks = []  # (doc_name, chunk_text)
        for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
            name = os.path.basename(path)
            text = open(path, encoding="utf-8").read()
            for c in chunk_text(text):
                self.chunks.append((name, c))
        self.emb = TfidfEmbedder().fit([c for _, c in self.chunks])
        self.vectors = [self.emb.embed(c) for _, c in self.chunks]

    def ask(self, question, k=3, threshold=0.18):
        qv = self.emb.embed(question)
        scored = sorted(
            ((cosine(qv, v), name, text)
             for v, (name, text) in zip(self.vectors, self.chunks)),
            reverse=True)
        top = [s for s in scored[:k] if s[0] >= threshold]
        if not top:
            return ("Not found in the document. I won't guess — "
                    "this information isn't in the uploaded documents.")
        score, name, text = top[0]
        return (f"Based on [{name}] (match {score:.2f}):\n{text}")

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    idx = DocIndex(os.path.join(here, "sample_docs"))
    print(f"AskMyDocs India — {len(idx.chunks)} chunks indexed. "
          f"Type a question, 'quit' to exit.\n")
    demo = ["What is the electricity bill amount and due date?",
            "What is the student's CGPA and college?",
            "What is the passport number?"]
    for q in demo:
        print("Q:", q); print(idx.ask(q)); print()
    while True:
        try: q = input("Ask: ").strip()
        except EOFError: break
        if q.lower() in ("quit", "exit", ""): break
        print(idx.ask(q), "\n")
