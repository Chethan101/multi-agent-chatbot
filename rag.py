"""RAG: uploaded PDF/TXT -> chunks -> embeddings -> in-memory FAISS index.

Embeddings come from the provider's FREE embedding API (Gemini). Providers
without one (Groq) and demo mode use a tiny local "hashing" embedding: pure
numpy, no model download, works offline. It matches keywords rather than
meaning, which is good enough for a demo and costs nothing.
"""

from __future__ import annotations

import io
import re
import zlib

import faiss
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
MAX_CHUNKS = 300     # keeps embedding calls inside free-tier limits
TOP_K = 3


class HashingEmbeddings(Embeddings):
    """Bag-of-words hashed into a fixed-size vector (no model, no network)."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        vec = np.zeros(self.dim, dtype="float32")
        for token in words + [a + " " + b for a, b in zip(words, words[1:])]:
            vec[zlib.crc32(token.encode()) % self.dim] += 1.0  # crc32 = stable hash
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def read_file(name: str, data: bytes) -> list[tuple[str, str]]:
    """Return [(label, text)] — one entry per PDF page, or one for a TXT file."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return [(f"{name} p.{i}", page.extract_text() or "")
                for i, page in enumerate(reader.pages, start=1)]
    return [(name, data.decode("utf-8", errors="ignore"))]


class DocIndex:
    """A FAISS index plus the chunk texts it was built from."""

    def __init__(self, chunks: list[dict], embeddings: Embeddings):
        self.chunks = chunks
        self.embeddings = embeddings
        vectors = self._to_matrix(embeddings.embed_documents([c["text"] for c in chunks]))
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine
        self.index.add(vectors)

    @staticmethod
    def _to_matrix(vectors: list[list[float]]) -> np.ndarray:
        matrix = np.array(vectors, dtype="float32")
        faiss.normalize_L2(matrix)
        return matrix

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        query_vec = self._to_matrix([self.embeddings.embed_query(query)])
        scores, ids = self.index.search(query_vec, min(k, len(self.chunks)))
        return [self.chunks[i] for score, i in zip(scores[0], ids[0]) if i >= 0 and score > 0]


def split_files(files: list[tuple[str, bytes]]) -> list[dict]:
    """Read and chunk all files into dicts: {source, chunk, text}."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for name, data in files:
        for label, text in read_file(name, data):
            for i, piece in enumerate(splitter.split_text(text), start=1):
                chunks.append({"source": label, "chunk": i, "text": piece})
    return chunks[:MAX_CHUNKS]


def build_index(files: list[tuple[str, bytes]], embeddings: Embeddings | None = None):
    """Build a DocIndex. Returns (index or None, note for the UI)."""
    chunks = split_files(files)
    if not chunks:
        return None, "No readable text found in the uploaded files."
    if embeddings is not None:
        try:
            return DocIndex(chunks, embeddings), f"Indexed {len(chunks)} chunks (provider embeddings)."
        except Exception as error:  # quota, bad key, network...
            note = f"Provider embeddings failed ({type(error).__name__}); used local hashing. "
            return DocIndex(chunks, HashingEmbeddings()), note + f"Indexed {len(chunks)} chunks."
    return DocIndex(chunks, HashingEmbeddings()), f"Indexed {len(chunks)} chunks (local hashing)."
