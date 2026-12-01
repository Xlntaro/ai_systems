"""Encode notebook passages with multilingual E5 and rank by cosine similarity."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from corpus import top_cells

DEFAULT_MODEL_DIR = Path.home() / ".cache" / "mkr1-e5"


class Embedder:
    def __init__(self, directory):
        tokenizer_path = directory / "tokenizer.json"
        model_path = directory / "model_int8.onnx"
        if not tokenizer_path.is_file() or not model_path.is_file():
            raise FileNotFoundError(f"У {directory} потрібні tokenizer.json і model_int8.onnx. Див. README.")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def encode(self, texts, prefix):
        tokens = self.tokenizer.encode_batch([f"{prefix}: {text}" for text in texts])
        mask = np.asarray([item.attention_mask for item in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([item.type_ids for item in tokens], dtype=np.int64),
        }
        hidden, = self.session.run(["last_hidden_state"], inputs)
        vectors = (hidden * mask[..., None].astype(np.float32)).sum(axis=1) / mask.sum(
            axis=1, keepdims=True
        ).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class SemanticSearch:
    def __init__(self, embedder, passages, vectors):
        self.embedder = embedder
        self.passages = passages
        self.vectors = vectors

    @classmethod
    def build(cls, embedder, passages):
        vectors = []
        for start in range(0, len(passages), 12):
            texts = [passage["text"] for passage in passages[start:start + 12]]
            vectors.append(embedder.encode(texts, "passage"))
        return cls(embedder, passages, np.concatenate(vectors))

    @classmethod
    def load(cls, embedder, index):
        with np.load(index, allow_pickle=False) as data:
            return cls(embedder, json.loads(data["passages"].item()), data["vectors"])

    def save(self, index):
        index = index.resolve()
        with NamedTemporaryFile(dir=index.parent, delete=False) as temporary:
            temp_path = Path(temporary.name)
            try:
                np.savez_compressed(temporary, vectors=self.vectors, passages=json.dumps(self.passages, ensure_ascii=False))
                temporary.close()
                temp_path.replace(index)
            finally:
                temp_path.unlink(missing_ok=True)

    def search(self, query, limit):
        vector = self.embedder.encode([query], "query")[0]
        return top_cells(self.passages, self.vectors @ vector, limit)


class HybridSearch:
    """Fuse the top 30 cells from each retriever using reciprocal rank fusion."""

    def __init__(self, semantic_engine):
        from corpus import LexicalSearch

        self.semantic = semantic_engine
        self.lexical = LexicalSearch(semantic_engine.passages)

    def search(self, query, limit):
        candidate_count = max(30, limit)
        dense = self.semantic.search(query, candidate_count)
        lexical = self.lexical.search(query, candidate_count)
        hits = {}
        for ranking in (dense, lexical):
            for rank, hit in enumerate(ranking, 1):
                key = (hit["path"], hit["cell"])
                if key not in hits:
                    hits[key] = {**hit, "score": 0.0}
                hits[key]["score"] += 1.0 / (10 + rank)
        ranked = sorted(hits.values(), key=lambda hit: hit["score"], reverse=True)[:limit]
        return [{**hit, "score": round(hit["score"], 6)} for hit in ranked]
