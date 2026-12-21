import os
import gc
import json
import time
import hashlib
import argparse
from pathlib import Path

os.environ["HF_HOME"] = r"C:\AI-Server\cache\huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import pandas as pd
import psutil
import torch

from transformers import AutoTokenizer, AutoModel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/reviews_standard.parquet"
SPLITS = ROOT / "data/splits/standard"

MODELS = [
    (
        "rubert",
        "DeepPavlov/rubert-base-cased",
        "4036cab694767a299f2b9e6492909664d9414229",
        512, 32, 768,
    ),
    (
        "sbert_ru",
        "ai-forever/sbert_large_nlu_ru",
        "89deeaa197d9d146e5763ac1f5fe32bf66817126",
        512, 32, 1024,
    ),
    (
        "sbert_multilingual",
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "4328cf26390c98c5e3c738b4460a05b95f4911f5",
        128, 64, 768,
    ),
]

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

OUT = ROOT / "artifacts/runs" / (
    "gpu_full_smoke" if args.smoke else "gpu_full"
)
OUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)

assert torch.cuda.is_available()

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2)
    raise RuntimeError(f"Cannot update {path}")

def progress(**payload):
    payload["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)

df = pd.read_parquet(DATA).set_index("review_id")
assert df.index.is_unique
assert len(df) == 47139

splits = {
    name: np.load(
        SPLITS / f"{name}_ids.npy",
        allow_pickle=False,
    )
    for name in ("train", "val", "test")
}

assert len(splits["train"]) == 32996
assert len(splits["val"]) == 7072
assert len(splits["test"]) == 7071

all_ids = np.concatenate(list(splits.values()))

assert len(np.unique(all_ids)) == len(df)
assert set(all_ids) == set(df.index)

hashes = {
    name: set(df.loc[ids, "text_hash"])
    for name, ids in splits.items()
}

assert not hashes["train"] & hashes["val"]
assert not hashes["train"] & hashes["test"]
assert not hashes["val"] & hashes["test"]

ids = (
    np.random.default_rng(42).choice(
        splits["train"], 256, replace=False
    )
    if args.smoke else np.sort(all_ids)
)

texts = df.loc[ids, "text"].astype(str).tolist()

signature = {
    "dataset_sha256": sha256(DATA),
    "script_sha256": sha256(Path(__file__)),
    "split_sha256": {
        name: sha256(SPLITS / f"{name}_ids.npy")
        for name in splits
    },
    "samples": len(ids),
    "seed": 42,
    "precision": "float16",
    "pooling": "masked_mean_l2",
    "aggregation": "token_weighted_chunk_mean_l2",
    "models": [list(m) for m in MODELS],
    "torch": torch.__version__,
}

manifest = OUT / "manifest.json"

if manifest.exists():
    assert json.loads(
        manifest.read_text(encoding="utf-8")
    ) == signature, "Cache signature mismatch"
else:
    write_json(manifest, signature)

np.save(OUT / "review_ids.npy", ids)

def encode_batch(model, tokenizer, chunks):
    inputs = []

    for chunk in chunks:
        if model.config.model_type == "bert":
            ids = [
                tokenizer.cls_token_id,
                *chunk,
                tokenizer.sep_token_id,
            ]
        elif model.config.model_type in ("xlm-roberta", "roberta"):
            ids = [
                tokenizer.bos_token_id,
                *chunk,
                tokenizer.eos_token_id,
            ]
        else:
            raise RuntimeError(
                f"Unsupported architecture: {model.config.model_type}"
            )

        assert all(token is not None for token in ids)

        inputs.append(ids)

    max_len = max(len(ids) for ids in inputs)
    pad_id = tokenizer.pad_token_id

    assert pad_id is not None

    input_ids = []
    attention_mask = []

    for ids in inputs:
        padding = max_len - len(ids)

        input_ids.append(ids + [pad_id] * padding)
        attention_mask.append(
            [1] * len(ids) + [0] * padding
        )

    batch = {
        "input_ids": torch.tensor(
            input_ids,
            dtype=torch.long,
            device="cuda",
        ),
        "attention_mask": torch.tensor(
            attention_mask,
            dtype=torch.long,
            device="cuda",
        ),
    }

    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1).float()

        pooled = (
            (hidden * mask).sum(1)
            / mask.sum(1).clamp(min=1)
        )

        pooled = torch.nn.functional.normalize(
            pooled, p=2, dim=1
        )

    return pooled.cpu().numpy()


def encode_reviews(model, tokenizer, reviews, limit, batch_size, dim):
    capacity = limit - tokenizer.num_special_tokens_to_add(
        pair=False
    )

    assert capacity > 0

    chunks, owners, weights = [], [], []

    tokenized = tokenizer(
        reviews,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )["input_ids"]

    for i, tokens in enumerate(tokenized):
        if not tokens:
            tokens = [tokenizer.unk_token_id]

        for start in range(0, len(tokens), capacity):
            chunk = tokens[start:start + capacity]
            chunks.append(chunk)
            owners.append(i)
            weights.append(len(chunk))

    sums = np.zeros((len(reviews), dim), dtype=np.float32)
    totals = np.zeros(len(reviews), dtype=np.float32)

    order = sorted(
        range(len(chunks)),
        key=lambda i: len(chunks[i]),
    )

    pos = 0

    while pos < len(order):
        indices = order[pos:pos + batch_size]

        try:
            vectors = encode_batch(
                model,
                tokenizer,
                [chunks[i] for i in indices],
            )
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()

            if batch_size == 1:
                raise

            batch_size = max(1, batch_size // 2)
            print("OOM: batch reduced to", batch_size, flush=True)
            continue

        for idx, vector in zip(indices, vectors):
            owner = owners[idx]
            weight = weights[idx]

            sums[owner] += vector * weight
            totals[owner] += weight

        pos += len(indices)

    sums /= totals[:, None]
    norms = np.linalg.norm(sums, axis=1, keepdims=True)

    sums /= np.maximum(norms, 1e-12)

    assert np.isfinite(sums).all()
    assert np.allclose(
        np.linalg.norm(sums, axis=1), 1.0, atol=1e-4
    )

    return sums, batch_size, len(chunks)

for name, model_id, revision, limit, batch_size, dim in MODELS:

    folder = OUT / name
    folder.mkdir(exist_ok=True)

    final_path = folder / "embeddings.npy"
    done_path = folder / "completed.json"

    if done_path.exists() and final_path.exists():
        matrix = np.load(final_path, mmap_mode="r")
        assert matrix.shape == (len(ids), dim)
        assert np.isfinite(matrix).all()
        assert sha256(final_path) == json.loads(
            done_path.read_text(encoding="utf-8")
        )["embedding_sha256"]
        del matrix

        print("SKIP COMPLETED:", name, flush=True)
        continue

    progress(
        model=name,
        status="LOADING",
        total=len(ids),
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
    )

    model = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
        dtype=torch.float16,
    ).to("cuda").eval()

    limit = min(
        limit,
        int(model.config.max_position_embeddings),
        int(tokenizer.model_max_length),
    )

    assert model.config.hidden_size == dim

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()
    block_size = 256
    total_chunks = 0
    compute_seconds = 0.0
    parts = []

    for start in range(0, len(texts), block_size):
        end = min(start + block_size, len(texts))
        part = folder / f"part_{start:06d}.npy"
        meta = folder / f"part_{start:06d}.json"

        if part.exists() and meta.exists():
            cached = np.load(part, allow_pickle=False)
            record = json.loads(meta.read_text(encoding="utf-8"))

            assert cached.shape == (end - start, dim)
            assert np.isfinite(cached).all()
            assert sha256(part) == record["sha256"]

            total_chunks += record["chunks"]
            compute_seconds += record["seconds"]
            del cached

        else:
            if psutil.virtual_memory().available < 1.5 * 1024**3:
                raise MemoryError("RAM reserve below 1.5 GiB")

            t0 = time.perf_counter()

            matrix, batch_size, n_chunks = encode_reviews(
                model,
                tokenizer,
                texts[start:end],
                limit,
                batch_size,
                dim,
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            tmp = part.with_suffix(".tmp.npy")
            np.save(tmp, matrix)
            os.replace(tmp, part)

            write_json(meta, {
                "chunks": n_chunks,
                "seconds": elapsed,
                "sha256": sha256(part),
            })

            total_chunks += n_chunks
            compute_seconds += elapsed

            del matrix

        parts.append(part)

        progress(
            model=name,
            status="RUNNING",
            processed=end,
            total=len(texts),
            percent=round(100 * end / len(texts), 2),
            batch_size=batch_size,
            chunks=total_chunks,
            inference_seconds=round(compute_seconds, 2),
            peak_vram_mb=round(
                torch.cuda.max_memory_allocated() / 1024**2, 2
            ),
            free_ram_gb=round(
                psutil.virtual_memory().available / 1024**3, 2
            ),
        )

    tmp = folder / "embeddings.tmp.npy"

    matrix = np.lib.format.open_memmap(
        tmp,
        mode="w+",
        dtype=np.float32,
        shape=(len(ids), dim),
    )

    offset = 0

    for part in parts:
        block = np.load(part, allow_pickle=False)
        matrix[offset:offset + len(block)] = block
        offset += len(block)

    assert offset == len(ids)
    assert np.isfinite(matrix).all()

    matrix.flush()
    del matrix

    os.replace(tmp, final_path)

    result = {
        "model": name,
        "revision": revision,
        "samples": len(ids),
        "dimension": dim,
        "max_length": limit,
        "chunks": total_chunks,
        "inference_seconds": compute_seconds,
        "session_seconds": time.perf_counter() - start_time,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "embedding_sha256": sha256(final_path),
    }

    write_json(done_path, result)

    progress(status="COMPLETED", **result)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

progress(
    status="ALL_COMPLETED",
    models=len(MODELS),
    samples=len(ids),
)

print("GPU_PIPELINE_OK", flush=True)
