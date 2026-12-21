import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "2"

import sys
import gc
import json
import time
import hashlib
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import joblib
import sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import (
    compute_detection_metrics,
    compute_sentiment_metrics,
)

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

GPU = ROOT / "artifacts/runs/gpu_full"
DATA = ROOT / "data/processed/reviews_standard.parquet"
SPLITS = ROOT / "data/splits/standard"

OUT = ROOT / "artifacts/runs" / (
    "gpu_classification_smoke"
    if args.smoke
    else "gpu_classification"
)

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

MODELS = [
    "rubert",
    "sbert_ru",
    "sbert_multilingual",
]

TASKS = [
    ("detection", "general"),
    ("detection", "food"),
    ("detection", "interior"),
    ("detection", "service"),
    ("sentiment", "food"),
    ("sentiment", "interior"),
    ("sentiment", "service"),
]

CONFIGS = []

for weight in (None, "balanced"):
    for embedding in MODELS:
        for classifier in ("logreg", "linearsvc"):
            CONFIGS.append({
                "id": f"G{len(CONFIGS)+1:02d}",
                "embedding": embedding,
                "classifier": classifier,
                "class_weight": weight,
                "C": 1.0,
            })

if args.smoke:
    CONFIGS = CONFIGS[:2]
    TASKS = [
        ("detection", "food"),
        ("sentiment", "food"),
    ]

def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)

def write_json(path, payload):
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=native,
        ),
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
    print(json.dumps(payload, default=native), flush=True)

def save_model(model, path):
    tmp = path.with_suffix(".tmp")
    joblib.dump(model, tmp)
    os.replace(tmp, path)

def save_predictions(path, ids, y_true, y_pred):
    tmp = path.with_suffix(".tmp")

    pd.DataFrame({
        "review_id": ids,
        "y_true": y_true,
        "y_pred": y_pred,
    }).to_csv(tmp, index=False)

    os.replace(tmp, path)

df = pd.read_parquet(DATA).set_index("review_id")

assert df.index.is_unique
assert len(df) == 47139

ids = np.load(
    GPU / "review_ids.npy",
    allow_pickle=False,
)

assert len(ids) == len(df)
assert len(np.unique(ids)) == len(df)
assert set(ids) == set(df.index)

position = pd.Series(
    np.arange(len(ids)),
    index=ids,
)

splits = {
    name: np.load(
        SPLITS / f"{name}_ids.npy",
        allow_pickle=False,
    )
    for name in ("train", "val", "test")
}

all_ids = np.concatenate(list(splits.values()))

assert len(all_ids) == len(df)
assert len(np.unique(all_ids)) == len(df)
assert set(all_ids) == set(ids)

hashes = {
    name: set(df.loc[values, "text_hash"])
    for name, values in splits.items()
}

assert not hashes["train"] & hashes["val"]
assert not hashes["train"] & hashes["test"]
assert not hashes["val"] & hashes["test"]

embedding_hashes = {}

for name in MODELS:
    path = GPU / name / "embeddings.npy"

    meta = json.loads(
        (GPU / name / "completed.json").read_text(
            encoding="utf-8"
        )
    )

    digest = sha256(path)
    assert digest == meta["embedding_sha256"]

    embedding_hashes[name] = digest

signature = {
    "dataset_sha256": sha256(DATA),
    "script_sha256": sha256(Path(__file__)),
    "evaluation_sha256": sha256(
        ROOT / "src/evaluation.py"
    ),
    "review_ids_sha256": sha256(
        GPU / "review_ids.npy"
    ),
    "split_sha256": {
        name: sha256(SPLITS / f"{name}_ids.npy")
        for name in splits
    },
    "embeddings": embedding_hashes,
    "configs": CONFIGS,
    "tasks": [list(t) for t in TASKS],
    "seed": SEED,
    "sklearn": sklearn.__version__,
    "smoke": args.smoke,
}

manifest = OUT / "manifest.json"

if manifest.exists():
    assert json.loads(
        manifest.read_text(encoding="utf-8")
    ) == signature, "Cache signature mismatch"
else:
    write_json(manifest, signature)

def get_data(matrix, split, task, aspect):
    selected = splits[split]

    labels = df.loc[
        selected,
        f"{aspect}_{task}",
    ]

    valid = labels.notna().to_numpy()

    selected = selected[valid]
    y = labels.to_numpy()[valid].astype(np.int64)

    if args.smoke and len(y) > 2000:
        rng = np.random.default_rng(SEED)

        keep = rng.choice(
            len(y),
            size=2000,
            replace=False,
        )

        selected = selected[keep]
        y = y[keep]

    expected = (
        {0, 1}
        if task == "detection"
        else {0, 1, 2}
    )

    assert set(np.unique(y)) == expected, (
        task, aspect, split, np.unique(y)
    )

    rows = position.loc[selected].to_numpy(
        dtype=np.int64
    )

    x = np.asarray(
        matrix[rows],
        dtype=np.float32,
    )

    return x, y, selected

def build_model(config):
    params = {
        "C": config["C"],
        "class_weight": config["class_weight"],
        "max_iter": 2000,
        "random_state": SEED,
    }

    if config["classifier"] == "logreg":
        return LogisticRegression(
            solver="lbfgs",
            **params,
        )

    return LinearSVC(
        dual="auto",
        **params,
    )

def metrics_for(task, model, x, y, pred):
    if task == "detection":
        scores = model.decision_function(x)

        return compute_detection_metrics(
            y,
            pred,
            scores,
        )

    return compute_sentiment_metrics(y, pred)

def primary(task, metrics):
    key = (
        "f1_pos"
        if task == "detection"
        else "macro_f1"
    )

    return float(metrics[key])

results = []
total = len(CONFIGS) * len(TASKS)
completed = 0

with threadpool_limits(limits=2):

    for config in CONFIGS:

        matrix = np.load(
            GPU / config["embedding"] / "embeddings.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        for task, aspect in TASKS:

            experiment = (
                f"{config['id']}_{task}_{aspect}"
            )

            folder = OUT / experiment
            folder.mkdir(exist_ok=True)

            result_path = folder / "result.json"

            if result_path.exists():
                result = json.loads(
                    result_path.read_text(
                        encoding="utf-8"
                    )
                )

                assert result["status"] == "COMPLETED"

                for name, digest in result["files"].items():
                    assert sha256(folder / name) == digest

                results.append(result)
                completed += 1

                progress(
                    status="RUNNING",
                    experiment=experiment,
                    completed=completed,
                    total=total,
                    cached=True,
                )

                continue

            if psutil.virtual_memory().available < 1.5 * 1024**3:
                raise MemoryError("RAM reserve below 1.5 GiB")

            progress(
                status="TRAINING",
                experiment=experiment,
                completed=completed,
                total=total,
            )

            x_train, y_train, _ = get_data(
                matrix, "train", task, aspect
            )

            x_val, y_val, val_ids = get_data(
                matrix, "val", task, aspect
            )

            model = build_model(config)

            start = time.perf_counter()

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x_train, y_train)

            fit_seconds = time.perf_counter() - start

            converged = not any(
                issubclass(w.category, ConvergenceWarning)
                for w in caught
            )

            start = time.perf_counter()
            pred = model.predict(x_val)
            predict_seconds = time.perf_counter() - start

            metrics = metrics_for(
                task, model, x_val, y_val, pred
            )

            save_model(
                model,
                folder / "model.joblib",
            )

            save_predictions(
                folder / "val_predictions.csv",
                val_ids,
                y_val,
                pred,
            )

            result = {
                "experiment": experiment,
                "status": "COMPLETED",
                **config,
                "task": task,
                "aspect": aspect,
                "split": "val",
                "n_train": len(y_train),
                "n_val": len(y_val),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
                "converged": converged,
                "warnings": [
                    str(w.message) for w in caught
                ],
                "primary_score": primary(task, metrics),
                "metrics": metrics,
                "files": {
                    name: sha256(folder / name)
                    for name in (
                        "model.joblib",
                        "val_predictions.csv",
                    )
                },
            }

            write_json(result_path, result)

            results.append(result)
            completed += 1

            progress(
                status="RUNNING",
                experiment=experiment,
                completed=completed,
                total=total,
                percent=round(
                    100 * completed / total, 2
                ),
                primary_score=result["primary_score"],
                fit_seconds=round(fit_seconds, 3),
                converged=converged,
                free_ram_gb=round(
                    psutil.virtual_memory().available
                    / 1024**3,
                    2,
                ),
            )

            del x_train, y_train, x_val, y_val
            del model, pred

            gc.collect()

        del matrix

assert len(results) == total

write_json(OUT / "validation_results.json", results)

summary = pd.DataFrame([
    {
        key: value
        for key, value in result.items()
        if key not in ("metrics", "files", "warnings")
    }
    for result in results
])

summary.to_csv(
    OUT / "validation_summary.csv",
    index=False,
)

winners = []

for task, aspect in TASKS:
    candidates = [
        result
        for result in results
        if result["task"] == task
        and result["aspect"] == aspect
        and result["converged"]
    ]

    if not candidates:
        raise RuntimeError(
            f"No converged model for {task}/{aspect}"
        )

    winner = sorted(
        candidates,
        key=lambda r: (
            -r["primary_score"],
            r["experiment"],
        ),
    )[0]

    winners.append(winner)

write_json(OUT / "validation_winners.json", winners)

progress(
    status="VALIDATION_COMPLETED",
    completed=completed,
    total=total,
    winners=len(winners),
)

if args.smoke:
    print("CLASSIFICATION_SMOKE_OK", flush=True)
else:
    print("GPU_CLASSIFICATION_VALIDATION_OK", flush=True)
