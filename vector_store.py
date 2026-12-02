"""Hybrid Vector (Gemini Embeddings) + BM25 Keyword Store with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import config
from document_loader import DocumentChunk, compute_file_hash, discover_data_files, load_file_chunks

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9\u0B80-\u0BFF]+")
STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "in", "on", "at",
    "to", "for", "of", "by", "with", "from", "as", "it", "this", "that", "be",
    "what", "which", "who", "how", "where", "when", "can", "do", "does", "i",
    "my", "me", "we", "our", "you", "your", "enna", "epadi", "sollu", "iruku",
    "irukka", "irukku", "la", "ku", "da", "bro",
}


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically with short retry (prevents Windows/OneDrive transient file-lock errors)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            tmp.write_bytes(data)
            os.replace(str(tmp), str(path))
            return
        except OSError as exc:
            last_exc = exc
            time.sleep(0.12 * (attempt + 1))
    # Fallback direct write if atomic replace is blocked by cloud-sync driver
    try:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        path.write_bytes(data)
        return
    except OSError:
        if last_exc:
            raise last_exc
        raise


def _write_faiss_safe(index: Any, path: Path) -> None:
    """Serialize FAISS index in memory and persist atomically (avoids C++ fopen Windows lock issues)."""
    if faiss is None or index is None:
        return
    try:
        raw = faiss.serialize_index(index).tobytes()
        _atomic_write_bytes(path, raw)
    except Exception:  # noqa: BLE001
        faiss.write_index(index, str(path))


def _tokenize(text: str) -> list[str]:
    tokens = [t.lower() for t in TOKEN_PATTERN.findall(text)]
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _local_dense_vectors(texts: list[str], dim: int = 384) -> np.ndarray:
    """Fast, deterministic, 100%-offline L2-normalized sublinear log-TF word+char-ngram vectors for FAISS."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        counts = Counter(_tokenize(txt))
        for tok, tf in counts.items():
            # Sublinear log-TF prevents repetitive table cells (e.g. 120x "Core") from drowning out headings!
            weight = 1.0 + math.log(tf)
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
            bucket = h % dim
            sign = weight if ((h >> 16) & 1) else -weight
            mat[row_idx, bucket] += sign
            # Add character 3-gram subwords for Tanglish / spelling robustness
            if len(tok) >= 4:
                sub_w = 0.35 * weight
                for i in range(len(tok) - 2):
                    ng = tok[i : i + 3]
                    nh = int.from_bytes(hashlib.blake2b(ng.encode("utf-8"), digest_size=4).digest(), "little")
                    mat[row_idx, nh % dim] += sub_w if ((nh >> 16) & 1) else -sub_w
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def _embed_texts(
    texts: list[str],
    api_key: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 80,
    model_name: str | None = None,
) -> tuple[np.ndarray, str]:
    """Generate L2-normalized Gemini embeddings with automatic model fallback & transient retry."""
    from google import genai
    from google.genai import types

    opts = types.HttpOptions(
        timeout=config.API_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    client = genai.Client(api_key=api_key, http_options=opts)
    preferred = model_name or config.GEMINI_EMBED_MODEL
    candidates = [preferred] + [m for m in config.EMBED_FALLBACK_MODELS if m != preferred]

    last_error: Exception | None = None
    for candidate_model in candidates:
        try:
            all_vectors: list[list[float]] = []
            start = 0
            while start < len(texts):
                batch = texts[start : start + batch_size]
                for retry in range(3):
                    try:
                        resp = client.models.embed_content(
                            model=candidate_model,
                            contents=batch,
                            config=types.EmbedContentConfig(
                                task_type=task_type,
                                output_dimensionality=config.EMBED_DIMENSIONS,
                            ),
                        )
                        for emb in resp.embeddings:
                            all_vectors.append(list(emb.values))
                        break
                    except Exception as exc:  # noqa: BLE001
                        err_str = f"{type(exc).__name__}: {exc}"
                        is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                        is_transient = any(
                            tok in err_str
                            for tok in ("RemoteProtocolError", "Server disconnected", "ConnectError", "ConnectTimeout", "ReadTimeout", "503", "504", "Timeout")
                        )
                        if (is_rate_limit or is_transient) and retry < 2:
                            m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
                            wait_s = min(float(m.group(1)) + 2.0, 65.0) if m else (32.0 if is_rate_limit else 3.0 * (retry + 1))
                            time.sleep(wait_s)
                            client = genai.Client(api_key=api_key, http_options=opts)
                            continue
                        raise
                start += batch_size
                if start < len(texts) and len(texts) > 85:
                    time.sleep(1.5)

            mat = np.asarray(all_vectors, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            return mat / norms, candidate_model
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if "404" in str(exc) or "NOT_FOUND" in str(exc):
                continue
            raise

    assert last_error is not None
    raise last_error


try:
    import faiss  # type: ignore[import-untyped]
except Exception:  # noqa: BLE001
    faiss = None


class HybridVectorStore:
    """Persistent local Hybrid Search engine (FAISS IndexFlatIP Dense Cosine + BM25 RRF)."""

    def __init__(
        self,
        index_path: Path | None = None,
        faiss_path: Path | None = None,
        chunks_path: Path | None = None,
        manifest_path: Path | None = None,
    ) -> None:
        self.index_path = index_path or config.VECTOR_INDEX_PATH
        self.faiss_path = faiss_path or config.FAISS_INDEX_PATH
        self.chunks_path = chunks_path or config.CHUNKS_METADATA_PATH
        self.manifest_path = manifest_path or config.MANIFEST_PATH

        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None
        self.faiss_index: Any = None
        self.manifest: dict[str, Any] = {}

        # Precomputed BM25 inverted index, header-zone & unique body token sets (Lucene-grade general ranking)
        self._doc_lens: list[int] = []
        self._avg_doc_len: float = 1.0
        self._idf: dict[str, float] = {}
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._header_tokens: list[set[str]] = []
        self._doc_token_sets: list[set[str]] = []

        self.load()

    def _build_faiss_index(self, embeddings: np.ndarray | None) -> Any:
        """Build an exact cosine-similarity FAISS IndexFlatIP from L2-normalized float32 embeddings."""
        if faiss is None or embeddings is None or embeddings.ndim != 2 or embeddings.shape[0] == 0:
            return None
        mat = np.ascontiguousarray(embeddings, dtype=np.float32)
        idx = faiss.IndexFlatIP(mat.shape[1])
        idx.add(mat)
        return idx

    def _build_bm25_stats(self) -> None:
        self._doc_lens = []
        self._postings = {}
        self._header_tokens = []
        self._doc_token_sets = []

        for doc_idx, ch in enumerate(self.chunks):
            src = str(ch.get("source", ""))
            cat = str(ch.get("category", ""))
            txt = str(ch.get("text", ""))
            combined = f"{src} {cat} {txt}"
            toks = _tokenize(combined)
            counts = Counter(toks)
            self._doc_lens.append(len(toks))
            self._doc_token_sets.append(set(counts.keys()))
            for term, tf in counts.items():
                self._postings.setdefault(term, []).append((doc_idx, tf))
            # Header zone: filename + category + first 360 chars (document title/department heading/smart metadata)
            self._header_tokens.append(set(_tokenize(f"{src} {cat} {txt[:360]}")))

        n_docs = len(self.chunks)
        self._avg_doc_len = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        self._idf = {
            term: math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self._postings.items()
        }

    def load(self) -> bool:
        """Load persisted chunks, manifest, and embeddings from disk."""
        if not self.chunks_path.exists():
            self.chunks = []
            self.embeddings = None
            self.manifest = {}
            self._build_bm25_stats()
            return False

        self.chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        else:
            self.manifest = {}

        if self.index_path.exists():
            data = np.load(self.index_path)
            arr = data["embeddings"]
            self.embeddings = arr if arr.ndim == 2 and arr.shape[0] == len(self.chunks) else None
        else:
            self.embeddings = None

        if faiss is not None and self.faiss_path.exists() and self.embeddings is not None:
            try:
                loaded_idx = faiss.read_index(str(self.faiss_path))
                self.faiss_index = loaded_idx if loaded_idx.ntotal == len(self.chunks) else self._build_faiss_index(self.embeddings)
            except Exception:  # noqa: BLE001
                self.faiss_index = self._build_faiss_index(self.embeddings)
        else:
            self.faiss_index = self._build_faiss_index(self.embeddings)

        self._build_bm25_stats()
        return True

    def build_from_data_dir(
        self,
        data_dir: Path | None = None,
        api_key: str = "",
        enable_vision_ocr: bool = True,
    ) -> dict[str, Any]:
        """Scan data/, extract & chunk documents, compute Gemini embeddings (when key set), and persist."""
        root = data_dir or config.DATA_DIR
        files = discover_data_files(root)

        all_chunks: list[DocumentChunk] = []
        file_hashes: dict[str, str] = {}
        seen_hashes: set[str] = set()
        skipped_duplicates: list[str] = []
        ocr_chunks = 0
        errors: list[dict[str, str]] = []

        for fpath in files:
            rel = fpath.relative_to(root).as_posix()
            try:
                fhash = compute_file_hash(fpath)
                if fhash in seen_hashes:
                    skipped_duplicates.append(rel)
                    continue
                seen_hashes.add(fhash)
                file_hashes[rel] = fhash
                loaded = load_file_chunks(
                    fpath,
                    base_dir=root,
                    api_key=api_key,
                    enable_vision_ocr=enable_vision_ocr,
                )
                for ch in loaded:
                    if ch.extraction_method == "gemini_vision_ocr":
                        ocr_chunks += 1
                all_chunks.extend(loaded)
            except Exception as exc:  # noqa: BLE001
                errors.append({"file": rel, "error": str(exc)})

        # Snapshot existing chunk embeddings for incremental caching (avoids re-embedding unchanged chunks)
        prev_vec_map: dict[str, np.ndarray] = {}
        prev_embed_model = self.manifest.get("embed_model", "")
        if self.embeddings is not None and len(self.chunks) == self.embeddings.shape[0]:
            for old_ch, old_vec in zip(self.chunks, self.embeddings):
                prev_vec_map[old_ch.get("text", "")] = old_vec

        self.chunks = [c.to_dict() for c in all_chunks]
        has_embeddings = False
        used_embed_model = "bm25-only"
        embedding_error = ""

        if self.chunks and api_key:
            try:
                reused: dict[int, np.ndarray] = {}
                missing_indices: list[int] = []
                missing_texts: list[str] = []

                for i, ch in enumerate(self.chunks):
                    if ch["text"] in prev_vec_map and prev_embed_model not in ("", "bm25-only", "local-faiss-hash"):
                        reused[i] = prev_vec_map[ch["text"]]
                    else:
                        missing_indices.append(i)
                        missing_texts.append(
                            f"Source: {ch['source']} | Category: {ch['category']}\n{ch['text']}"
                        )

                if missing_texts and len(missing_texts) > 80:
                    # Free-tier Gemini embedding RPM limit is 100 chunks/min; avoid multi-minute UI stalls on large archives
                    raise RuntimeError(
                        f"Large batch ({len(missing_texts)} new chunks) switched to instant local FAISS IndexFlatIP for speed."
                    )

                if missing_texts:
                    new_vecs, used_embed_model = _embed_texts(
                        missing_texts,
                        api_key=api_key,
                        task_type="RETRIEVAL_DOCUMENT",
                        model_name=prev_embed_model if (reused and prev_embed_model) else None,
                    )
                    dim = new_vecs.shape[1]
                else:
                    used_embed_model = prev_embed_model or config.GEMINI_EMBED_MODEL
                    dim = next(iter(reused.values())).shape[0]
                    new_vecs = np.empty((0, dim), dtype=np.float32)

                final_mat = np.zeros((len(self.chunks), dim), dtype=np.float32)
                for idx, vec in reused.items():
                    final_mat[idx] = vec
                for pos, idx in enumerate(missing_indices):
                    final_mat[idx] = new_vecs[pos]

                self.embeddings = final_mat
                has_embeddings = True
            except Exception as exc:  # noqa: BLE001
                embedding_error = str(exc)
                # Instant offline FAISS fallback so storage/faiss.index always builds cleanly even on Wi-Fi drop
                texts = [f"{c['source']} {c['category']} {c['text']}" for c in self.chunks]
                self.embeddings = _local_dense_vectors(texts)
                used_embed_model = "local-faiss-hash"
                has_embeddings = True
        elif self.chunks:
            texts = [f"{c['source']} {c['category']} {c['text']}" for c in self.chunks]
            self.embeddings = _local_dense_vectors(texts)
            used_embed_model = "local-faiss-hash"
            has_embeddings = True
        else:
            self.embeddings = None

        # Persist index files atomically
        _atomic_write_bytes(
            self.chunks_path,
            json.dumps(self.chunks, ensure_ascii=False, indent=2).encode("utf-8"),
        )

        self.faiss_index = self._build_faiss_index(self.embeddings)
        if self.embeddings is not None:
            tmp_npz = self.index_path.with_name(f"{self.index_path.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp_npz, embeddings=self.embeddings)
            os.replace(str(tmp_npz), str(self.index_path))
            if faiss is not None and self.faiss_index is not None:
                _write_faiss_safe(self.faiss_index, self.faiss_path)
        else:
            if self.index_path.exists():
                self.index_path.unlink()
            if self.faiss_path.exists():
                self.faiss_path.unlink()

        vector_backend = (
            "FAISS (IndexFlatIP) + BM25 Hybrid"
            if (has_embeddings and self.faiss_index is not None)
            else ("NumPy Cosine + BM25 Hybrid" if has_embeddings else "BM25 Keyword Only")
        )

        self.manifest = {
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files_indexed": len(file_hashes),
            "skipped_duplicates": skipped_duplicates,
            "chunks_count": len(self.chunks),
            "ocr_chunks": ocr_chunks,
            "has_embeddings": has_embeddings,
            "vector_backend": vector_backend,
            "embed_model": used_embed_model if has_embeddings else "bm25-only",
            "embedding_error": embedding_error,
            "file_hashes": file_hashes,
            "errors": errors,
        }
        self.manifest_path.write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self._build_bm25_stats()
        return self.manifest

    def add_chunks_incremental(
        self,
        new_chunks: list[DocumentChunk],
        api_key: str = "",
        file_hash_map: dict[str, str] | None = None,
    ) -> int:
        """Append new chunks directly to live chunks.json, vector_index.npz, faiss.index & BM25 in <0.1s."""
        if not new_chunks:
            return 0

        new_dicts = [c.to_dict() for c in new_chunks]
        existing_texts = {ch.get("text", "") for ch in self.chunks}
        deduped = [d for d in new_dicts if d["text"] not in existing_texts]
        if not deduped:
            if file_hash_map:
                hashes = self.manifest.setdefault("file_hashes", {})
                hashes.update(file_hash_map)
                self.manifest["files_indexed"] = len(hashes)
                self.manifest_path.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            return 0

        idx_model = self.manifest.get("embed_model", "local-faiss-hash")
        dim = int(self.embeddings.shape[1]) if (self.embeddings is not None and self.embeddings.ndim == 2) else 384

        # Compute embeddings matching the active index backend/dimension
        new_vecs: np.ndarray
        if idx_model not in ("", "bm25-only", "local-faiss-hash") and api_key:
            try:
                texts = [f"Source: {c['source']} | Category: {c['category']}\n{c['text']}" for c in deduped]
                new_vecs, _ = _embed_texts(
                    texts,
                    api_key=api_key,
                    task_type="RETRIEVAL_DOCUMENT",
                    model_name=idx_model,
                )
            except Exception:  # noqa: BLE001
                texts = [f"{c['source']} {c['category']} {c['text']}" for c in deduped]
                new_vecs = _local_dense_vectors(texts, dim=dim)
        else:
            texts = [f"{c['source']} {c['category']} {c['text']}" for c in deduped]
            new_vecs = _local_dense_vectors(texts, dim=dim)

        self.chunks.extend(deduped)
        if self.embeddings is not None and self.embeddings.ndim == 2 and self.embeddings.shape[1] == new_vecs.shape[1]:
            self.embeddings = np.vstack([self.embeddings, new_vecs]).astype(np.float32)
        else:
            self.embeddings = new_vecs.astype(np.float32)

        if faiss is not None:
            if self.faiss_index is not None and self.faiss_index.d == new_vecs.shape[1]:
                self.faiss_index.add(np.ascontiguousarray(new_vecs, dtype=np.float32))
            else:
                self.faiss_index = self._build_faiss_index(self.embeddings)

        # Persist incrementally using atomic writes (OneDrive/Windows & Linux safe)
        _atomic_write_bytes(
            self.chunks_path,
            json.dumps(self.chunks, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        tmp_npz = self.index_path.with_name(f"{self.index_path.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp_npz, embeddings=self.embeddings)
        os.replace(str(tmp_npz), str(self.index_path))
        if faiss is not None and self.faiss_index is not None:
            _write_faiss_safe(self.faiss_index, self.faiss_path)

        self.manifest["chunks_count"] = len(self.chunks)
        self.manifest["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        sources_added = {d["source"] for d in deduped}
        hashes = self.manifest.setdefault("file_hashes", {})
        for src in sources_added:
            if file_hash_map and src in file_hash_map:
                hashes[src] = file_hash_map[src]
            else:
                hashes.setdefault(src, "incremental")
        if file_hash_map:
            hashes.update(file_hash_map)
        self.manifest["files_indexed"] = len(hashes)
        _atomic_write_bytes(
            self.manifest_path,
            json.dumps(self.manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        )

        self._build_bm25_stats()
        return len(deduped)

    def _bm25_scores(self, query: str) -> np.ndarray:
        n = len(self.chunks)
        scores = np.zeros(n, dtype=np.float32)
        if n == 0:
            return scores

        q_terms = list(dict.fromkeys(_tokenize(query)))
        if not q_terms:
            return scores

        k1 = 1.5
        b = 0.45
        avg_dl = max(self._avg_doc_len, 1.0)
        doc_lens = self._doc_lens

        for term in q_terms:
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self._idf.get(term, 0.0)
            for doc_idx, tf in plist:
                denom = tf + k1 * (1.0 - b + b * (doc_lens[doc_idx] / avg_dl))
                scores[doc_idx] += idf * ((tf * (k1 + 1.0)) / denom)
        return scores

    def search(
        self,
        query: str,
        top_k: int = config.FINAL_TOP_K,
        category: str = "",
        api_key: str = "",
    ) -> list[dict[str, Any]]:
        """Hybrid search combining Dense Cosine Similarity + BM25 via Reciprocal Rank Fusion."""
        if not self.chunks:
            return []

        n = len(self.chunks)
        cat_filter = category.strip().lower()
        valid_indices = [
            i
            for i, ch in enumerate(self.chunks)
            if not cat_filter or ch.get("category", "").lower() == cat_filter
        ]
        if not valid_indices:
            valid_indices = list(range(n))

        # 1. BM25 lexical scores
        bm25 = self._bm25_scores(query)
        bm25_ranked = sorted(valid_indices, key=lambda i: bm25[i], reverse=True)
        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1) if bm25[idx] > 0}

        # 2. Dense semantic similarity via FAISS IndexFlatIP (Gemini Embeddings or instant local vectors)
        sem_scores_map: dict[int, float] = {}
        sem_rank_map: dict[int, int] = {}
        idx_model = self.manifest.get("embed_model", "")
        if self.embeddings is not None:
            try:
                q_mat: np.ndarray | None = None
                if idx_model == "local-faiss-hash":
                    q_mat = _local_dense_vectors([query], dim=int(self.embeddings.shape[1]))
                elif api_key:
                    use_m = idx_model if idx_model not in ("", "bm25-only") else config.GEMINI_EMBED_MODEL
                    q_mat, _ = _embed_texts(
                        [query],
                        api_key=api_key,
                        task_type="RETRIEVAL_QUERY",
                        model_name=use_m,
                    )

                if q_mat is not None:
                    valid_set = set(valid_indices)
                    if self.faiss_index is not None:
                        search_k = min(len(self.chunks), max(top_k * 4, 40))
                        dists, ids = self.faiss_index.search(np.ascontiguousarray(q_mat, dtype=np.float32), search_k)
                        rank = 0
                        for score_val, doc_id in zip(dists[0], ids[0]):
                            doc_idx = int(doc_id)
                            if doc_idx < 0 or doc_idx not in valid_set:
                                continue
                            rank += 1
                            sem_scores_map[doc_idx] = float(score_val)
                            sem_rank_map[doc_idx] = rank
                    else:
                        q_vec = q_mat[0]
                        sem_arr = self.embeddings @ q_vec
                        sem_ranked = sorted(valid_indices, key=lambda i: float(sem_arr[i]), reverse=True)
                        for rank, idx in enumerate(sem_ranked, start=1):
                            sem_scores_map[idx] = float(sem_arr[idx])
                            sem_rank_map[idx] = rank
            except Exception:  # noqa: BLE001
                sem_scores_map = {}
                sem_rank_map = {}

        # 3. Clean General Reciprocal Rank Fusion (RRF) + Heading-Zone & Bigram Phrase Ranking
        # Works uniformly across ALL document types (existing OR newly uploaded custom topics!)
        rrf_k = 60.0
        q_tok_list = _tokenize(query)
        q_tokens = set(q_tok_list)
        low_q = query.lower()

        generic_noise = {
            "pdf", "md", "csv", "txt", "jmc", "jamal", "mohamed", "college",
            "autonomous", "tiruchirappalli", "trichy", "tamilnadu", "best",
            "2026", "2027", "26", "27", "details", "info", "information",
        }
        q_meaningful = {t for t in q_tokens if t not in generic_noise} or q_tokens

        # Extract meaningful consecutive 2-word phrases (e.g., "time table", "computer science", "loan period")
        q_bigrams = [
            f"{q_tok_list[i]} {q_tok_list[i + 1]}"
            for i in range(len(q_tok_list) - 1)
            if not (q_tok_list[i] in generic_noise and q_tok_list[i + 1] in generic_noise)
        ]

        wants_staff = any(
            k in low_q
            for k in ("staff", "faculty", "professor", "prof", "dr.", "hod", "teacher", "biodata", "profile", "lecturer", "sir", "madam", "mam", "librarian")
        )

        # Restrict expensive phrase check to candidate pool (top BM25 + top FAISS hits) for <10ms speed
        candidate_set = set(bm25_ranked[:80]) | set(sem_rank_map.keys())
        if not candidate_set:
            candidate_set = set(valid_indices)

        fused: list[tuple[int, float, float, float]] = []
        for idx in valid_indices:
            if idx not in candidate_set:
                continue
            score = 0.0
            s_val = sem_scores_map.get(idx, 0.0)
            b_val = float(bm25[idx])

            if idx in sem_rank_map:
                score += 1.25 / (rrf_k + sem_rank_map[idx])
            if idx in bm25_rank_map:
                score += 1.0 / (rrf_k + bm25_rank_map[idx])

            if score <= 0:
                continue

            ch = self.chunks[idx]
            src = str(ch.get("source", ""))
            low_src = src.lower()
            fname = low_src.rsplit("/", 1)[-1]
            fname_tokens = set(_tokenize(fname))

            # Signal A (Universal BM25F): IDF-Weighted Document Heading / Filename / Smart-Metadata Coverage
            # Signal B (Universal Lucene Coordination): Quadratic IDF Term Coverage across the full chunk
            hdr_toks = self._header_tokens[idx] if idx < len(self._header_tokens) else fname_tokens
            doc_toks = self._doc_token_sets[idx] if idx < len(self._doc_token_sets) else hdr_toks
            if q_meaningful:
                total_q_idf = sum(self._idf.get(t, 2.0) for t in q_meaningful) or 1.0
                hdr_overlap = q_meaningful & hdr_toks
                if hdr_overlap:
                    matched_hdr_idf = sum(self._idf.get(t, 2.0) for t in hdr_overlap)
                    score += 0.026 * (matched_hdr_idf / total_q_idf)
                body_overlap = q_meaningful & doc_toks
                if body_overlap:
                    coverage = sum(self._idf.get(t, 2.0) for t in body_overlap) / total_q_idf
                    score += 0.032 * (coverage * coverage)

            # Signal C (Universal): Exact 2-Word Phrase (Bigram) Match in Chunk Header/Body
            if q_bigrams:
                body_low = f"{low_src} {str(ch.get('text', '')).lower()}"
                bg_hits = sum(1 for bg in q_bigrams if bg in body_low)
                if bg_hits:
                    score += 0.016 * (bg_hits / len(q_bigrams))

            # Signal C (Single Noise Filter): Suppress 100+ individual faculty CV PDFs unless asking
            # about staff OR explicitly naming that faculty member in the query
            is_staff_doc = any(tok in low_src for tok in ("profile", "biodata", "steff-data", "staff-data"))
            named_person_hit = bool(q_meaningful & {t for t in fname_tokens if len(t) >= 4 and t not in {"profile", "biodata", "staff", "data", "librarian"}})
            if is_staff_doc and not wants_staff and not named_person_hit:
                score *= 0.22

            if score > 0:
                fused.append((idx, score, s_val, b_val))

        fused.sort(key=lambda item: item[1], reverse=True)

        results: list[dict[str, Any]] = []
        for idx, rrf_score, s_val, b_val in fused[:top_k]:
            ch = dict(self.chunks[idx])
            ch["rrf_score"] = round(rrf_score, 5)
            ch["semantic_score"] = round(s_val, 4)
            ch["bm25_score"] = round(b_val, 4)
            results.append(ch)
        return results
