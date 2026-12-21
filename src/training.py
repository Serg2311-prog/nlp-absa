"""Experiment registry, training helpers and atomic result persistence."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import ensure_directories
from src.evaluation import compute_detection_metrics, compute_sentiment_metrics, primary_score
from src.experiment_meta import verify_result_integrity
from src.models import compatible, create_classifier
from src.resource_monitor import release_memory, snapshot
from src import runtime


def experiment_id(**parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def result_path(exp_id: str) -> Path:
    return Path(runtime.get("metrics")) / f"{exp_id}.json"


def is_completed(exp_id: str, *, require_integrity: bool = True) -> bool:
    path = result_path(exp_id)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if data.get("status") == "RUNNING":
        # Crash leftover — treat as incomplete so it can be redone.
        return False
    if data.get("status") != "COMPLETED":
        return False
    if require_integrity:
        expected = runtime.integrity()
        if expected:
            ok, _ = verify_result_integrity(data, expected)
            return ok
    return True


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_directories()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_predictions(exp_id: str, y_true: np.ndarray, y_pred: np.ndarray, ids: np.ndarray | None = None) -> Path:
    ensure_directories()
    path = Path(runtime.get("predictions")) / f"{exp_id}.npz"
    payload = {"y_true": y_true, "y_pred": y_pred}
    if ids is not None:
        payload["ids"] = ids
    np.savez_compressed(path, **payload)
    return path


def append_registry(row: dict[str, Any]) -> None:
    ensure_directories()
    path = Path(runtime.get("metrics")) / "registry.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def train_and_evaluate(
    *,
    exp_id: str,
    task: str,
    aspect: str,
    X_train,
    y_train: np.ndarray,
    X_eval,
    y_eval: np.ndarray,
    classifier: str,
    class_weight: str | None,
    C: float,
    max_iter: int,
    random_state: int,
    n_jobs: int,
    split_name: str,
    meta: dict[str, Any] | None = None,
    resume: bool = True,
    save_model: bool = False,
    eval_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit classifier and evaluate on a single split (val or test)."""
    ensure_directories()
    if resume and is_completed(exp_id):
        return json.loads(result_path(exp_id).read_text(encoding="utf-8"))

    integ = runtime.integrity()
    payload: dict[str, Any] = {
        "experiment_id": exp_id,
        "profile": runtime.profile(),
        "task": task,
        "aspect": aspect,
        "classifier": classifier,
        "class_weight": class_weight,
        "C": C,
        "split": split_name,
        "status": "RUNNING",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "meta": meta or {},
        "resources_before": snapshot().to_dict(),
        "dataset_hash": integ.get("dataset_hash"),
        "config_hash": integ.get("config_hash"),
        "code_version": integ.get("code_version"),
        "split_hash": integ.get("split_hash"),
        "stage": integ.get("stage"),
    }
    atomic_write_json(result_path(exp_id), payload)

    ok, reason = compatible(classifier, X_train)
    if not ok:
        payload.update({"status": "SKIPPED", "error": reason, "finished_utc": datetime.now(timezone.utc).isoformat()})
        atomic_write_json(result_path(exp_id), payload)
        append_registry(payload)
        return payload

    # Drop undefined labels
    mask_tr = ~np.isnan(y_train.astype(float))
    mask_ev = ~np.isnan(y_eval.astype(float))
    y_tr = y_train[mask_tr].astype(int)
    y_ev = y_eval[mask_ev].astype(int)
    X_tr = X_train[mask_tr]
    X_ev = X_eval[mask_ev]
    ids_ev = eval_ids[mask_ev] if eval_ids is not None else None

    if len(np.unique(y_tr)) < 2:
        payload.update(
            {
                "status": "SKIPPED",
                "error": "degenerate_train_labels",
                "finished_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        atomic_write_json(result_path(exp_id), payload)
        append_registry(payload)
        return payload

    clf = create_classifier(
        classifier,
        class_weight=class_weight,
        C=C,
        max_iter=max_iter,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    t0 = time.perf_counter()
    try:
        clf.fit(X_tr, y_tr)
        train_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_pred = clf.predict(X_ev)
        infer_sec = time.perf_counter() - t1

        y_score = None
        if task == "detection" and hasattr(clf, "decision_function"):
            try:
                scores = clf.decision_function(X_ev)
                y_score = scores if np.ndim(scores) == 1 else scores[:, -1]
            except Exception:
                y_score = None
        elif task == "detection" and hasattr(clf, "predict_proba"):
            try:
                y_score = clf.predict_proba(X_ev)[:, 1]
            except Exception:
                y_score = None

        if task == "detection":
            metrics = compute_detection_metrics(y_ev, y_pred, y_score)
        else:
            metrics = compute_sentiment_metrics(y_ev, y_pred)

        save_predictions(exp_id, y_ev, y_pred, ids_ev)
        if save_model:
            joblib.dump(clf, Path(runtime.get("models")) / f"{exp_id}.joblib")

        after = snapshot()
        payload.update(
            {
                "status": "COMPLETED",
                "metrics": metrics,
                "primary_score": primary_score(task, metrics),
                "n_train": int(len(y_tr)),
                "n_eval": int(len(y_ev)),
                "train_sec": train_sec,
                "inference_sec": infer_sec,
                "peak_memory_rss_gb": after.process_rss_gb,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "resources_after": after.to_dict(),
            }
        )
    except Exception as exc:  # noqa: BLE001
        payload.update(
            {
                "status": "FAILED",
                "error": repr(exc),
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "resources_after": snapshot().to_dict(),
            }
        )
    finally:
        release_memory()

    atomic_write_json(result_path(exp_id), payload)
    append_registry(
        {
            "experiment_id": exp_id,
            "task": task,
            "aspect": aspect,
            "classifier": classifier,
            "status": payload["status"],
            "primary_score": payload.get("primary_score"),
            "split": split_name,
        }
    )
    return payload
