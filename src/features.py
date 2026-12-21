"""Sparse and dense feature extractors (memory-aware)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import FEATURES_DIR, ensure_directories


FeatureKind = Literal["word_tfidf", "char_tfidf", "hybrid_tfidf", "w2v", "fasttext"]


@dataclass
class FeatureBundle:
    kind: str
    X_train: Any
    X_val: Any
    X_test: Any
    meta: dict[str, Any] = field(default_factory=dict)
    vectorizer: Any = None
    embedding_model: Any = None


def _dtype(name: str):
    return np.float32 if name == "float32" else np.float64


def build_word_tfidf(
    train_texts: list[str],
    val_texts: list[str],
    test_texts: list[str],
    *,
    max_features: int = 50000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
    dtype: str = "float32",
) -> FeatureBundle:
    t0 = time.perf_counter()
    vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        dtype=_dtype(dtype),
    )
    X_train = vec.fit_transform(train_texts)
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    X_val = vec.transform(val_texts)
    X_test = vec.transform(test_texts)
    t_transform = time.perf_counter() - t1
    meta = {
        "kind": "word_tfidf",
        "n_features": int(X_train.shape[1]),
        "fit_sec": t_fit,
        "transform_sec": t_transform,
        "max_features": max_features,
        "ngram_range": list(ngram_range),
        "min_df": min_df,
        "max_df": max_df,
        "sublinear_tf": sublinear_tf,
        "dtype": dtype,
        "nnz_train": int(X_train.nnz),
    }
    return FeatureBundle("word_tfidf", X_train, X_val, X_test, meta, vectorizer=vec)


def build_char_tfidf(
    train_texts: list[str],
    val_texts: list[str],
    test_texts: list[str],
    *,
    max_features: int = 80000,
    ngram_range: tuple[int, int] = (3, 5),
    analyzer: str = "char_wb",
    min_df: int = 3,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
    dtype: str = "float32",
) -> FeatureBundle:
    t0 = time.perf_counter()
    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        dtype=_dtype(dtype),
    )
    X_train = vec.fit_transform(train_texts)
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    X_val = vec.transform(val_texts)
    X_test = vec.transform(test_texts)
    t_transform = time.perf_counter() - t1
    meta = {
        "kind": "char_tfidf",
        "n_features": int(X_train.shape[1]),
        "fit_sec": t_fit,
        "transform_sec": t_transform,
        "max_features": max_features,
        "ngram_range": list(ngram_range),
        "analyzer": analyzer,
        "min_df": min_df,
        "max_df": max_df,
        "sublinear_tf": sublinear_tf,
        "dtype": dtype,
        "nnz_train": int(X_train.nnz),
    }
    return FeatureBundle("char_tfidf", X_train, X_val, X_test, meta, vectorizer=vec)


def build_hybrid_tfidf(
    word_bundle: FeatureBundle,
    char_bundle: FeatureBundle,
) -> FeatureBundle:
    """Horizontal stack of sparse word and char TF-IDF (no densification)."""
    t0 = time.perf_counter()
    X_train = sparse.hstack([word_bundle.X_train, char_bundle.X_train], format="csr")
    X_val = sparse.hstack([word_bundle.X_val, char_bundle.X_val], format="csr")
    X_test = sparse.hstack([word_bundle.X_test, char_bundle.X_test], format="csr")
    meta = {
        "kind": "hybrid_tfidf",
        "n_features": int(X_train.shape[1]),
        "fit_sec": 0.0,
        "transform_sec": time.perf_counter() - t0,
        "word_features": word_bundle.meta.get("n_features"),
        "char_features": char_bundle.meta.get("n_features"),
        "nnz_train": int(X_train.nnz),
    }
    return FeatureBundle("hybrid_tfidf", X_train, X_val, X_test, meta)


def _tokenize(text: str) -> list[str]:
    return [t for t in str(text).split() if t]


def _docs_to_matrix(
    texts: list[str],
    model,
    *,
    vector_size: int,
    use_fasttext: bool,
) -> np.ndarray:
    vectors = np.zeros((len(texts), vector_size), dtype=np.float32)
    known = 0
    total = 0
    for i, text in enumerate(texts):
        toks = _tokenize(text)
        if not toks:
            continue
        acc = []
        for tok in toks:
            total += 1
            if use_fasttext:
                acc.append(model.wv[tok])
                known += 1
            else:
                if tok in model.wv:
                    acc.append(model.wv[tok])
                    known += 1
        if acc:
            vectors[i] = np.mean(acc, axis=0)
    coverage = known / total if total else 0.0
    vectors = normalize(vectors, norm="l2", axis=1, copy=False)
    return vectors, coverage


def build_word2vec(
    train_texts: list[str],
    val_texts: list[str],
    test_texts: list[str],
    *,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 3,
    epochs: int = 10,
    seed: int = 42,
    workers: int = 1,
) -> FeatureBundle:
    from gensim.models import Word2Vec

    t0 = time.perf_counter()
    sentences = [_tokenize(t) for t in train_texts]
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        seed=seed,
        epochs=epochs,
        sg=1,
    )
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    X_train, cov_train = _docs_to_matrix(train_texts, model, vector_size=vector_size, use_fasttext=False)
    X_val, cov_val = _docs_to_matrix(val_texts, model, vector_size=vector_size, use_fasttext=False)
    X_test, cov_test = _docs_to_matrix(test_texts, model, vector_size=vector_size, use_fasttext=False)
    t_transform = time.perf_counter() - t1
    meta = {
        "kind": "w2v",
        "n_features": vector_size,
        "fit_sec": t_fit,
        "transform_sec": t_transform,
        "vocab_size": len(model.wv),
        "coverage_train": cov_train,
        "coverage_val": cov_val,
        "coverage_test": cov_test,
        "epochs": epochs,
        "vector_size": vector_size,
    }
    return FeatureBundle("w2v", X_train, X_val, X_test, meta, embedding_model=model)


def build_fasttext(
    train_texts: list[str],
    val_texts: list[str],
    test_texts: list[str],
    *,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 3,
    epochs: int = 10,
    bucket: int = 100000,
    seed: int = 42,
    workers: int = 1,
) -> FeatureBundle:
    from gensim.models import FastText

    t0 = time.perf_counter()
    sentences = [_tokenize(t) for t in train_texts]
    model = FastText(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        seed=seed,
        epochs=epochs,
        bucket=bucket,
        sg=1,
    )
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    X_train, cov_train = _docs_to_matrix(train_texts, model, vector_size=vector_size, use_fasttext=True)
    X_val, cov_val = _docs_to_matrix(val_texts, model, vector_size=vector_size, use_fasttext=True)
    X_test, cov_test = _docs_to_matrix(test_texts, model, vector_size=vector_size, use_fasttext=True)
    t_transform = time.perf_counter() - t1
    meta = {
        "kind": "fasttext",
        "n_features": vector_size,
        "fit_sec": t_fit,
        "transform_sec": t_transform,
        "vocab_size": len(model.wv),
        "coverage_train": cov_train,
        "coverage_val": cov_val,
        "coverage_test": cov_test,
        "epochs": epochs,
        "vector_size": vector_size,
        "bucket": bucket,
    }
    return FeatureBundle("fasttext", X_train, X_val, X_test, meta, embedding_model=model)


def save_sparse(path: Path, matrix: sparse.spmatrix) -> None:
    ensure_directories()
    path.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(path, matrix)


def load_sparse(path: Path) -> sparse.spmatrix:
    return sparse.load_npz(path)


def save_dense(path: Path, matrix: np.ndarray) -> None:
    ensure_directories()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)


def save_feature_meta(name: str, meta: dict[str, Any]) -> Path:
    ensure_directories()
    path = FEATURES_DIR / f"{name}_meta.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
