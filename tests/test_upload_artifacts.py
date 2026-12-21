import errno
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import types

import scripts.upload_artifacts as ua


def _sha256(data: bytes) -> str:
    """Return the SHA-256 hex digest for small fake test files."""
    return hashlib.sha256(data).hexdigest()


def _make_staging_dir(
    staging_root: Path,
    experiment_id: str = "experiment_01",
    *,
    best_bytes: bytes = b"fake-best-weights",
    last_bytes: bytes = b"fake-last-weights",
    results_text: str = "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n1,0.80,0.50\n",
    args_text: str = "task: detect\nepochs: 10\nimgsz: 640\n",
    metadata_override: dict | None = None,
) -> Path:
    """Create a fake staging directory matching scripts/collect_artifacts.py output."""
    staging_dir = staging_root / experiment_id
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Write all five required fake experiment artifacts.
    (staging_dir / "best.pt").write_bytes(best_bytes)
    (staging_dir / "last.pt").write_bytes(last_bytes)
    (staging_dir / "results.csv").write_text(results_text, encoding="utf-8")
    (staging_dir / "args.yaml").write_text(args_text, encoding="utf-8")

    metadata = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "collection_timestamp": "2026-12-21T06:00:00+00:00",
        "checkpoints": {
            "best.pt": {
                "filename": "best.pt",
                "source_relative_path": "weights/best.pt",
                "size_bytes": len(best_bytes),
                "sha256": _sha256(best_bytes),
            },
            "last.pt": {
                "filename": "last.pt",
                "source_relative_path": "weights/last.pt",
                "size_bytes": len(last_bytes),
                "sha256": _sha256(last_bytes),
            },
        },
        "artifacts": {
            "results.csv": {
                "filename": "results.csv",
                "source_relative_path": "results.csv",
                "size_bytes": len(results_text.encode("utf-8")),
                "sha256": _sha256(results_text.encode("utf-8")),
            },
            "args.yaml": {
                "filename": "args.yaml",
                "source_relative_path": "args.yaml",
                "size_bytes": len(args_text.encode("utf-8")),
                "sha256": _sha256(args_text.encode("utf-8")),
            },
        },
    }
    if metadata_override is not None:
        metadata = metadata_override

    (staging_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return staging_dir


def _make_snapshot_dir(
    snapshot_dir: Path,
    *,
    existing_experiments: dict[str, dict[str, bytes]] | None = None,
    dataset_metadata: dict | None = None,
    extra_root_files: dict[str, bytes] | None = None,
) -> Path:
    """Create a fake base Kaggle Dataset snapshot directory."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    # Populate any earlier experiment folders to confirm they stay intact.
    if existing_experiments:
        for exp_id, files in existing_experiments.items():
            exp_dir = snapshot_dir / exp_id
            exp_dir.mkdir(parents=True, exist_ok=True)
            for name, content in files.items():
                (exp_dir / name).write_bytes(content)

    # Write optional dataset-metadata.json (absent on /kaggle/input mounts).
    if dataset_metadata is not None:
        (snapshot_dir / "dataset-metadata.json").write_text(
            json.dumps(dataset_metadata, indent=2) + "\n",
            encoding="utf-8",
        )

    # Write optional root-level dataset files such as a README.
    if extra_root_files:
        for name, content in extra_root_files.items():
            (snapshot_dir / name).write_bytes(content)

    return snapshot_dir


def test_successful_upload_preparation_and_dataset_metadata(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")
    staging_dir = _make_staging_dir(staging_root, "experiment_01")

    summary = ua.prepare_upload_snapshot(
        "experiment_01",
        staging_root=staging_root,
        dataset_dir=snapshot_dir,
        upload_root=upload_root,
    )

    upload_dir = summary["upload_dir"]
    assert upload_dir == (upload_root / "prepared").resolve()
    assert summary["dataset_slug"] == ua.DATASET_SLUG
    assert summary["replaced_existing"] is False

    # Confirm the prepared experiment folder holds exactly the five required files.
    exp_files = sorted(p.name for p in (upload_dir / "experiment_01").iterdir())
    assert exp_files == sorted(ua.REQUIRED_EXPERIMENT_FILES)

    # Confirm dataset-metadata.json targets the existing private Kaggle Dataset.
    dataset_meta = json.loads((upload_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert dataset_meta["id"] == "sankethmadane/edgenav-experiment-artifacts"
    assert dataset_meta["title"]
    assert dataset_meta["licenses"]

    # Confirm source staging files and source snapshot were not modified.
    assert (staging_dir / "best.pt").read_bytes() == b"fake-best-weights"
    assert not (snapshot_dir / "experiment_01").exists()


def test_unrelated_files_in_staging_are_excluded(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")
    staging_dir = _make_staging_dir(staging_root, "experiment_01")

    # Add extra unrelated files and fake secret files inside staging.
    (staging_dir / "notes.txt").write_text("unrelated note", encoding="utf-8")
    (staging_dir / "kaggle.json").write_text('{"key":"secret"}', encoding="utf-8")
    (staging_dir / ".env").write_text("KAGGLE_API_TOKEN=secret", encoding="utf-8")

    summary = ua.prepare_upload_snapshot(
        "experiment_01",
        staging_root=staging_root,
        dataset_dir=snapshot_dir,
        upload_root=upload_root,
    )

    # Only dataset-metadata.json and the five required files should appear in the upload.
    assert sorted(summary["included_files"]) == sorted(
        [
            "dataset-metadata.json",
            *(f"experiment_01/{name}" for name in ua.REQUIRED_EXPERIMENT_FILES),
        ]
    )


def test_credential_file_inside_snapshot_is_rejected(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    _make_staging_dir(staging_root, "experiment_01")
    snapshot_dir = _make_snapshot_dir(
        tmp_path / "snapshot",
        extra_root_files={"kaggle.json": b'{"username":"u","key":"k"}'},
    )

    try:
        ua.prepare_upload_snapshot(
            "experiment_01",
            staging_root=staging_root,
            dataset_dir=snapshot_dir,
            upload_root=upload_root,
        )
        raise AssertionError("Expected RuntimeError for credential file in snapshot")
    except RuntimeError as exc:
        assert "credential" in str(exc).lower()


def test_missing_staging_dir_and_missing_or_empty_files(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")

    # Missing staging directory.
    try:
        ua.prepare_upload_snapshot(
            "experiment_01",
            staging_root=staging_root,
            dataset_dir=snapshot_dir,
            upload_root=upload_root,
        )
        raise AssertionError("Expected FileNotFoundError for missing staging dir")
    except FileNotFoundError as exc:
        assert "Staging directory does not exist" in str(exc)

    # Missing each required file one at a time.
    for filename in ua.REQUIRED_EXPERIMENT_FILES:
        exp_id = f"miss_{filename.replace('.', '_')}"
        staging_dir = _make_staging_dir(staging_root, exp_id)
        (staging_dir / filename).unlink()
        try:
            ua.prepare_upload_snapshot(
                exp_id,
                staging_root=staging_root,
                dataset_dir=snapshot_dir,
                upload_root=upload_root,
            )
            raise AssertionError(f"Expected FileNotFoundError for missing {filename}")
        except FileNotFoundError as exc:
            assert filename in str(exc)

    # Empty (0-byte) required checkpoint.
    empty_dir = _make_staging_dir(staging_root, "empty_best")
    (empty_dir / "best.pt").write_bytes(b"")
    try:
        ua.prepare_upload_snapshot(
            "empty_best",
            staging_root=staging_root,
            dataset_dir=snapshot_dir,
            upload_root=upload_root,
        )
        raise AssertionError("Expected FileNotFoundError for empty best.pt")
    except FileNotFoundError as exc:
        assert "Empty (0-byte)" in str(exc)


def test_invalid_experiment_ids_are_rejected(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")

    for bad_id in ("", "   ", ".", "..", "../escape", "a/b", r"a\b", "exp..01"):
        try:
            ua.prepare_upload_snapshot(
                bad_id,
                staging_root=staging_root,
                dataset_dir=snapshot_dir,
                upload_root=upload_root,
            )
            raise AssertionError(f"Expected ValueError for {bad_id!r}")
        except ValueError:
            pass


def test_invalid_metadata_and_wrong_dataset_id_fail(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")

    # Corrupted metadata.json.
    bad_json = _make_staging_dir(staging_root, "bad_json")
    (bad_json / "metadata.json").write_text("{broken json", encoding="utf-8")
    try:
        ua.prepare_upload_snapshot("bad_json", staging_root=staging_root, dataset_dir=snapshot_dir, upload_root=upload_root)
        raise AssertionError("Expected ValueError for corrupted metadata.json")
    except ValueError as exc:
        assert "Failed to parse" in str(exc)

    # Missing experiment_id inside metadata.json.
    _make_staging_dir(staging_root, "missing_id", metadata_override={"schema_version": 1})
    try:
        ua.prepare_upload_snapshot("missing_id", staging_root=staging_root, dataset_dir=snapshot_dir, upload_root=upload_root)
        raise AssertionError("Expected ValueError for missing experiment_id")
    except ValueError as exc:
        assert "experiment_id" in str(exc)

    # Mismatched experiment_id inside metadata.json.
    _make_staging_dir(staging_root, "wrong_id", metadata_override={"experiment_id": "other_exp"})
    try:
        ua.prepare_upload_snapshot("wrong_id", staging_root=staging_root, dataset_dir=snapshot_dir, upload_root=upload_root)
        raise AssertionError("Expected ValueError for mismatched experiment_id")
    except ValueError as exc:
        assert "mismatch" in str(exc)

    # dataset-metadata.json pointing to a different dataset slug.
    _make_staging_dir(staging_root, "good_exp")
    wrong_ds = _make_snapshot_dir(
        tmp_path / "wrong_ds",
        dataset_metadata={"id": "someone/other-dataset", "title": "Wrong"},
    )
    try:
        ua.prepare_upload_snapshot("good_exp", staging_root=staging_root, dataset_dir=wrong_ds, upload_root=upload_root)
        raise AssertionError("Expected ValueError for wrong dataset ID")
    except ValueError as exc:
        assert "mismatch" in str(exc)


def test_hash_mismatch_and_copy_integrity_failure_preserve_previous_upload(tmp_path, monkeypatch):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")

    # Prepare a valid initial upload snapshot.
    _make_staging_dir(staging_root, "experiment_01", best_bytes=b"valid-v1")
    summary = ua.prepare_upload_snapshot(
        "experiment_01",
        staging_root=staging_root,
        dataset_dir=snapshot_dir,
        upload_root=upload_root,
    )
    prepared_best = summary["upload_dir"] / "experiment_01" / "best.pt"
    assert prepared_best.read_bytes() == b"valid-v1"

    # Case A: staged best.pt no longer matches metadata.json SHA-256.
    bad_dir = _make_staging_dir(staging_root, "experiment_02", best_bytes=b"orig")
    (bad_dir / "best.pt").write_bytes(b"tampered")
    try:
        ua.prepare_upload_snapshot(
            "experiment_02",
            staging_root=staging_root,
            dataset_dir=snapshot_dir,
            upload_root=upload_root,
        )
        raise AssertionError("Expected RuntimeError for metadata hash mismatch")
    except RuntimeError as exc:
        assert "integrity check failed" in str(exc).lower()
    assert prepared_best.read_bytes() == b"valid-v1"

    # Case B: corruption introduced during copy.
    _make_staging_dir(staging_root, "experiment_03", best_bytes=b"good-copy-src")
    real_copy2 = shutil.copy2

    def corrupt_copy(src, dst, *args, **kwargs):
        out = real_copy2(src, dst, *args, **kwargs)
        if Path(src).name == "best.pt":
            Path(dst).write_bytes(b"corrupted-after-copy")
        return out

    monkeypatch.setattr(ua.shutil, "copy2", corrupt_copy)
    try:
        ua.prepare_upload_snapshot(
            "experiment_03",
            staging_root=staging_root,
            dataset_dir=snapshot_dir,
            upload_root=upload_root,
        )
        raise AssertionError("Expected RuntimeError for copy hash mismatch")
    except RuntimeError as exc:
        assert "copied SHA-256" in str(exc)

    # Previous valid prepared upload snapshot must remain completely intact.
    assert prepared_best.read_bytes() == b"valid-v1"
    assert [p for p in upload_root.iterdir() if p.name.startswith(".")] == []


def test_preserves_earlier_experiments_and_protects_duplicates(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(
        tmp_path / "snapshot",
        existing_experiments={
            "experiment_01": {
                "best.pt": b"old-exp1-best",
                "last.pt": b"old-exp1-last",
                "stale_file.txt": b"remove-only-on-overwrite",
            }
        },
        extra_root_files={"README.md": b"Dataset overview"},
        dataset_metadata={"id": ua.DATASET_SLUG, "title": "EdgeNav Custom Title"},
    )
    _make_staging_dir(staging_root, "experiment_01", best_bytes=b"new-exp1-best")
    _make_staging_dir(staging_root, "experiment_02", best_bytes=b"exp2-best")

    # Adding a new experiment preserves experiment_01 and README.md and custom title.
    summary = ua.prepare_upload_snapshot(
        "experiment_02",
        staging_root=staging_root,
        dataset_dir=snapshot_dir,
        upload_root=upload_root,
    )
    upload_dir = summary["upload_dir"]
    assert (upload_dir / "experiment_01" / "best.pt").read_bytes() == b"old-exp1-best"
    assert (upload_dir / "experiment_02" / "best.pt").read_bytes() == b"exp2-best"
    assert (upload_dir / "README.md").read_bytes() == b"Dataset overview"
    dataset_meta = json.loads((upload_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert dataset_meta["title"] == "EdgeNav Custom Title"

    # Re-uploading experiment_01 without --overwrite is rejected.
    try:
        ua.prepare_upload_snapshot(
            "experiment_01",
            staging_root=staging_root,
            dataset_dir=snapshot_dir,
            upload_root=upload_root,
            overwrite=False,
        )
        raise AssertionError("Expected FileExistsError for duplicate experiment")
    except FileExistsError as exc:
        assert "already exists" in str(exc)

    # Explicit --overwrite replaces experiment_01 cleanly (including removing stale file).
    summary_ow = ua.prepare_upload_snapshot(
        "experiment_01",
        staging_root=staging_root,
        dataset_dir=snapshot_dir,
        upload_root=upload_root,
        overwrite=True,
    )
    assert summary_ow["replaced_existing"] is True
    assert (upload_dir / "experiment_01" / "best.pt").read_bytes() == b"new-exp1-best"
    assert not (upload_dir / "experiment_01" / "stale_file.txt").exists()
    # Original snapshot remains untouched.
    assert (snapshot_dir / "experiment_01" / "best.pt").read_bytes() == b"old-exp1-best"
    assert (snapshot_dir / "experiment_01" / "stale_file.txt").exists()


def test_snapshot_equals_upload_dir_tracks_replaced_existing_accurately(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    initial_snapshot = _make_snapshot_dir(tmp_path / "initial_snapshot")
    _make_staging_dir(staging_root, "experiment_01", best_bytes=b"exp1-best")
    _make_staging_dir(staging_root, "experiment_02", best_bytes=b"exp2-best")

    first = ua.prepare_upload_snapshot(
        "experiment_01",
        staging_root=staging_root,
        dataset_dir=initial_snapshot,
        upload_root=upload_root,
    )
    # Reuse the prepared upload folder as the base snapshot for experiment_02.
    second = ua.prepare_upload_snapshot(
        "experiment_02",
        staging_root=staging_root,
        dataset_dir=first["upload_dir"],
        upload_root=upload_root,
        overwrite=True,
    )
    assert second["replaced_existing"] is False
    assert (second["upload_dir"] / "experiment_01" / "best.pt").read_bytes() == b"exp1-best"
    assert (second["upload_dir"] / "experiment_02" / "best.pt").read_bytes() == b"exp2-best"


def test_missing_dataset_snapshot_fails_clearly(tmp_path):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    _make_staging_dir(staging_root, "experiment_01")

    # No explicit --dataset-dir and no default Kaggle mount present.
    try:
        ua.prepare_upload_snapshot(
            "experiment_01",
            staging_root=staging_root,
            dataset_dir=None,
            upload_root=upload_root,
            kaggle_input_candidates=(tmp_path / "nonexistent_mount",),
        )
        raise AssertionError("Expected FileNotFoundError when snapshot cannot be found")
    except FileNotFoundError as exc:
        assert ua.DATASET_SLUG in str(exc)

    # Explicit --dataset-dir pointing to a nonexistent path.
    try:
        ua.prepare_upload_snapshot(
            "experiment_01",
            staging_root=staging_root,
            dataset_dir=tmp_path / "missing_snapshot",
            upload_root=upload_root,
        )
        raise AssertionError("Expected FileNotFoundError for missing --dataset-dir")
    except FileNotFoundError as exc:
        assert "does not exist" in str(exc)


def test_dry_run_skips_auth_and_upload(tmp_path, monkeypatch, capsys):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")
    _make_staging_dir(staging_root, "experiment_01")

    # Fail loudly if dry-run ever touches auth or invokes the Kaggle CLI.
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Dry run must not call auth or Kaggle CLI")

    monkeypatch.setattr(ua, "resolve_kaggle_auth_env", fail_if_called)
    monkeypatch.setattr(ua, "run_kaggle_upload", fail_if_called)
    monkeypatch.setattr(
        "sys.argv",
        [
            "upload_artifacts.py",
            "experiment_01",
            "--dataset-dir",
            str(snapshot_dir),
            "--staging-root",
            str(staging_root),
            "--upload-root",
            str(upload_root),
            "--dry-run",
        ],
    )

    exit_code = ua.main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Experiment ID     : experiment_01" in captured.out
    assert f"Target dataset    : {ua.DATASET_SLUG}" in captured.out
    assert "Dry run           : Yes" in captured.out
    assert "Total upload size :" in captured.out
    assert "experiment_01/best.pt" in captured.out
    assert "no upload performed" in captured.out.lower()
    assert captured.err == ""


def test_auth_resolution_kaggle_secrets_local_and_missing(tmp_path, monkeypatch):
    # Ensure no Kaggle secret module leaks from host.
    monkeypatch.setattr(ua, "_load_kaggle_secret_token", lambda: None)

    # Case 1: Missing all auth raises clear instructions.
    fake_home = tmp_path / "empty_home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    try:
        ua.resolve_kaggle_auth_env(base_env={})
        raise AssertionError("Expected RuntimeError when auth is missing")
    except RuntimeError as exc:
        assert "KAGGLE_API_TOKEN_Experiments_Automatic_exp_workflow" in str(exc)
        assert "KAGGLE_API_TOKEN" in str(exc)
        assert "kaggle.json" in str(exc)

    # Case 2: KAGGLE_API_TOKEN in environment is forwarded and marked for redaction.
    env, secrets = ua.resolve_kaggle_auth_env(base_env={"KAGGLE_API_TOKEN": "super-secret-env"})
    assert env["KAGGLE_API_TOKEN"] == "super-secret-env"
    assert "super-secret-env" in secrets

    # Case 3: Kaggle Notebook UserSecretsClient reads the custom secret label
    # and exports it under KAGGLE_API_TOKEN for the Kaggle CLI.
    fake_module = types.ModuleType("kaggle_secrets")

    class FakeSecretsClient:
        def get_secret(self, name):
            assert name == "KAGGLE_API_TOKEN_Experiments_Automatic_exp_workflow"
            return "super-secret-kaggle"

    fake_module.UserSecretsClient = FakeSecretsClient
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_module)
    monkeypatch.undo()  # Restore _load_kaggle_secret_token while re-applying module injection.
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_module)
    env, secrets = ua.resolve_kaggle_auth_env(base_env={})
    assert env["KAGGLE_API_TOKEN"] == "super-secret-kaggle"
    assert "super-secret-kaggle" in secrets

    # Case 4: Local ~/.kaggle/access_token works without KAGGLE_API_TOKEN env var.
    monkeypatch.setattr(ua, "_load_kaggle_secret_token", lambda: None)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    kaggle_dir = fake_home / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "access_token").write_text("local-token", encoding="utf-8")
    env, _ = ua.resolve_kaggle_auth_env(base_env={})
    assert "KAGGLE_API_TOKEN" not in env


def test_kaggle_cli_arguments_and_secret_redaction(tmp_path, monkeypatch, capsys):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")
    _make_staging_dir(staging_root, "experiment_01")

    captured_calls: list[tuple[list[str], dict, dict]] = []
    secret_token = "tok_ultra_secret_value_12345"

    monkeypatch.setattr(ua.shutil, "which", lambda name, path=None: "/usr/bin/kaggle")
    monkeypatch.setattr(
        ua,
        "resolve_kaggle_auth_env",
        lambda: ({"KAGGLE_API_TOKEN": secret_token, "PATH": "/usr/bin"}, [secret_token]),
    )

    def fake_run(cmd, env=None, capture_output=False, text=False, check=False):
        captured_calls.append((cmd, env, {"capture_output": capture_output, "text": text, "check": check}))
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=f"Dataset version uploaded cleanly ({secret_token})",
            stderr="",
        )

    monkeypatch.setattr(ua.subprocess, "run", fake_run)
    monkeypatch.setattr(
        "sys.argv",
        [
            "upload_artifacts.py",
            "experiment_01",
            "--dataset-dir",
            str(snapshot_dir),
            "--staging-root",
            str(staging_root),
            "--upload-root",
            str(upload_root),
            "--message",
            "Upload experiment_01 checkpoint",
        ],
    )

    exit_code = ua.main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert len(captured_calls) == 1
    cmd, env, kwargs = captured_calls[0]
    assert cmd == [
        "/usr/bin/kaggle",
        "datasets",
        "version",
        "-p",
        str((upload_root / "prepared").resolve()),
        "-m",
        "Upload experiment_01 checkpoint",
        "--dir-mode",
        "zip",
    ]
    assert "--delete-old-versions" not in cmd
    assert env["KAGGLE_API_TOKEN"] == secret_token
    assert kwargs["capture_output"] is True and kwargs["text"] is True and kwargs["check"] is False

    # Token must never appear in stdout, stderr, or any written file.
    assert secret_token not in captured.out
    assert secret_token not in captured.err
    assert "[REDACTED]" in captured.out
    for written_file in (upload_root / "prepared").rglob("*"):
        if written_file.is_file():
            assert secret_token.encode("utf-8") not in written_file.read_bytes()


def test_kaggle_cli_failure_never_claims_success(tmp_path, monkeypatch, capsys):
    staging_root = tmp_path / "staging"
    upload_root = tmp_path / "upload"
    snapshot_dir = _make_snapshot_dir(tmp_path / "snapshot")
    _make_staging_dir(staging_root, "experiment_01")

    secret_token = "tok_fail_secret_67890"
    monkeypatch.setattr(ua.shutil, "which", lambda name, path=None: "/usr/bin/kaggle")
    monkeypatch.setattr(
        ua,
        "resolve_kaggle_auth_env",
        lambda: ({"KAGGLE_API_TOKEN": secret_token, "PATH": "/usr/bin"}, [secret_token]),
    )
    monkeypatch.setattr(
        ua.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr=f"401 Unauthorized for token {secret_token}",
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "upload_artifacts.py",
            "experiment_01",
            "--dataset-dir",
            str(snapshot_dir),
            "--staging-root",
            str(staging_root),
            "--upload-root",
            str(upload_root),
        ],
    )

    exit_code = ua.main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Uploaded successfully" not in captured.out
    assert "Kaggle CLI upload failed with exit code 1" in captured.err
    assert secret_token not in captured.err
    assert "[REDACTED]" in captured.err


def test_oserror_reports_concise_message_to_stderr(monkeypatch, capsys):
    def raise_disk_full(**_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", "/tmp/best.pt")

    monkeypatch.setattr(ua, "prepare_upload_snapshot", raise_disk_full)
    monkeypatch.setattr("sys.argv", ["upload_artifacts.py", "experiment_01"])

    exit_code = ua.main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Error: Filesystem error" in captured.err
    assert "No space left on device" in captured.err
    assert "Traceback" not in captured.err
