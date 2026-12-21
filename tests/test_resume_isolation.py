"""Resume integrity and smoke/standard path isolation."""

from src.experiment_meta import profile_dirs, verify_result_integrity
from src.runtime import activate_profile
from src.training import is_completed, result_path, atomic_write_json


def test_profile_dirs_disjoint():
    smoke = profile_dirs("smoke")
    std = profile_dirs("standard")
    assert smoke["metrics"] != std["metrics"]
    assert smoke["splits"] != std["splits"]


def test_running_not_completed(tmp_path=None):
    activate_profile("standard")
    exp = "test_running_exp_001"
    path = result_path(exp)
    atomic_write_json(
        path,
        {
            "experiment_id": exp,
            "status": "RUNNING",
            "profile": "standard",
            "dataset_hash": "x",
            "config_hash": "y",
            "code_version": "z",
            "split_hash": "s",
        },
    )
    assert is_completed(exp, require_integrity=False) is False
    path.unlink(missing_ok=True)


def test_integrity_dataset_mismatch_rejects():
    activate_profile("standard")
    exp = "test_integrity_exp_002"
    path = result_path(exp)
    atomic_write_json(
        path,
        {
            "experiment_id": exp,
            "status": "COMPLETED",
            "profile": "standard",
            "dataset_hash": "aaa",
            "config_hash": "bbb",
            "code_version": "ccc",
            "split_hash": "ddd",
        },
    )
    from src import runtime

    runtime.set_integrity(
        {
            "profile": "standard",
            "dataset_hash": "OTHER",
            "config_hash": "bbb",
            "code_version": "ccc",
            "split_hash": "ddd",
        }
    )
    assert is_completed(exp, require_integrity=True) is False
    ok, _ = verify_result_integrity(
        {"status": "COMPLETED", "profile": "standard", "dataset_hash": "aaa", "split_hash": "ddd"},
        {"profile": "standard", "dataset_hash": "OTHER", "split_hash": "ddd"},
    )
    assert ok is False
    # Resource-only config hash drift must not invalidate completed runs
    ok2, _ = verify_result_integrity(
        {"status": "COMPLETED", "profile": "standard", "dataset_hash": "aaa", "split_hash": "ddd", "config_hash": "old"},
        {"profile": "standard", "dataset_hash": "aaa", "split_hash": "ddd", "config_hash": "new"},
    )
    assert ok2 is True
    path.unlink(missing_ok=True)
