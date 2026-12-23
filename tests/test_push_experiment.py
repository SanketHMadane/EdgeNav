import json
from pathlib import Path
import subprocess
import sys
import types

import scripts.push_experiment as pe


def _make_published_experiment(
    repo_root: Path,
    experiment_id: str = "experiment_01",
    *,
    metadata_override: dict | None = None,
) -> Path:
    """Create a temporary published experiment folder matching publish_experiment.py output."""
    exp_dir = repo_root / "experiments" / experiment_id
    (exp_dir / "configs").mkdir(parents=True, exist_ok=True)
    (exp_dir / "results").mkdir(parents=True, exist_ok=True)

    (exp_dir / "README.md").write_text(f"# {experiment_id}\n", encoding="utf-8")
    (exp_dir / "configs" / "args.yaml").write_text("task: detect\nepochs: 10\n", encoding="utf-8")
    (exp_dir / "results" / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.80\n", encoding="utf-8")

    metadata = {"schema_version": 1, "experiment_id": experiment_id}
    if metadata_override is not None:
        metadata = metadata_override
    (exp_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return exp_dir


class FakeGitRunner:
    """Mock subprocess.run for Git commands so tests never touch the network."""

    def __init__(
        self,
        repo_root: Path,
        *,
        remote_url: str = "https://github.com/SanketHMadane/EdgeNav.git",
        branch: str = "experiments",
        staged_before: list[str] | None = None,
        staged_after_add: list[str] | None = None,
        exp_status: str = "?? experiments/experiment_01/README.md\0",
        remote_ref_exists: bool = True,
        outgoing_commits: list[dict] | None = None,
        committed_hash: str = "abc1234567890abcdef1234567890abcdef123456",
        committed_message: str = "Add experiment_01 baseline record",
        push_returncode: int = 0,
        push_stdout: str = "",
        push_stderr: str = "",
        inspect_askpass=None,
    ):
        self.repo_root = repo_root
        self.remote_url = remote_url
        self.branch = branch
        self.staged_before = list(staged_before or [])
        self.staged_after_add = staged_after_add
        self.exp_status = exp_status
        self.remote_ref_exists = remote_ref_exists
        self.outgoing_commits = list(outgoing_commits or [])
        self.committed_hash = committed_hash
        self.committed_message = committed_message
        self.push_returncode = push_returncode
        self.push_stdout = push_stdout
        self.push_stderr = push_stderr
        self.inspect_askpass = inspect_askpass
        self.add_called = False
        self.commit_called = False
        self.calls: list[tuple[list[str], dict | None]] = []

    def _current_outgoing(self) -> list[dict]:
        """Return outgoing commits including the commit created during this run."""
        commits = list(self.outgoing_commits)
        if self.commit_called:
            files = (
                list(self.staged_after_add)
                if self.staged_after_add is not None
                else list(self.staged_before)
            )
            commits.insert(
                0,
                {
                    "hash": self.committed_hash,
                    "message": self.committed_message,
                    "files": files,
                },
            )
        return commits

    def __call__(self, cmd, cwd=None, env=None, capture_output=False, text=False, check=False):
        args = list(cmd[1:])
        self.calls.append((args, env))

        if args == ["rev-parse", "--show-toplevel"]:
            return subprocess.CompletedProcess(cmd, 0, f"{self.repo_root}\n", "")
        if args == ["remote", "get-url", "origin"]:
            return subprocess.CompletedProcess(cmd, 0, f"{self.remote_url}\n", "")
        if args == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, f"{self.branch}\n", "")
        if args == ["diff", "--cached", "--name-only", "-z"]:
            if self.add_called and self.staged_after_add is not None:
                items = self.staged_after_add
            else:
                items = self.staged_before
            payload = "".join(f"{item}\0" for item in items)
            return subprocess.CompletedProcess(cmd, 0, payload, "")
        if args[:4] == ["status", "--porcelain", "-z", "-uall"]:
            return subprocess.CompletedProcess(cmd, 0, self.exp_status, "")
        if args[:3] == ["rev-parse", "--verify", "--quiet"]:
            return subprocess.CompletedProcess(cmd, 0 if self.remote_ref_exists else 1, "", "")
        if args[:2] == ["rev-list", "--count"]:
            return subprocess.CompletedProcess(cmd, 0, f"{len(self._current_outgoing())}\n", "")
        if args[:2] == ["log", "--format=%H%x1f%s%x1e"]:
            payload = "".join(
                f"{item['hash']}\x1f{item['message']}\x1e"
                for item in self._current_outgoing()
            )
            return subprocess.CompletedProcess(cmd, 0, payload, "")
        if args[:4] == ["show", "--name-only", "--pretty=format:", "-z"]:
            commit_hash = args[4]
            for item in self._current_outgoing():
                if item["hash"] == commit_hash:
                    payload = "".join(f"{path}\0" for path in item["files"])
                    return subprocess.CompletedProcess(cmd, 0, payload, "")
            raise AssertionError(f"Unknown commit hash in fake git show: {commit_hash}")
        if args[:2] == ["add", "-A"]:
            self.add_called = True
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if args[:1] == ["commit"]:
            self.commit_called = True
            if "-m" in args:
                self.committed_message = args[args.index("-m") + 1]
            return subprocess.CompletedProcess(cmd, 0, "[experiments abc1234] committed\n", "")
        if "push" in args:
            if self.inspect_askpass is not None:
                self.inspect_askpass(args, env)
            return subprocess.CompletedProcess(cmd, self.push_returncode, self.push_stdout, self.push_stderr)

        raise AssertionError(f"Unexpected git command in test: {cmd}")


def _install_fake_kaggle_secrets(monkeypatch, token: str | None = "ghp_fake_test_token", error: Exception | None = None):
    """Inject a fake kaggle_secrets module for notebook auth testing."""
    fake_module = types.ModuleType("kaggle_secrets")

    class FakeSecretsClient:
        def get_secret(self, name):
            assert name == "GITHUB_TOKEN_EdgeNav_Experiments"
            if error is not None:
                raise error
            return token

    fake_module.UserSecretsClient = FakeSecretsClient
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_module)


def test_valid_experiment_commits_only_experiment_dir_and_pushes(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    fake_git = FakeGitRunner(
        tmp_path,
        staged_after_add=[
            "experiments/experiment_01/README.md",
            "experiments/experiment_01/configs/args.yaml",
            "experiments/experiment_01/metadata.json",
            "experiments/experiment_01/results/results.csv",
        ],
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)
    monkeypatch.setattr(pe, "resolve_github_auth", lambda: (None, "local_git"))

    result = pe.push_experiment("experiment_01", cwd=tmp_path)

    assert result["committed"] is True
    assert result["pushed"] is True
    assert result["commit_message"] == "Add experiment_01 baseline record"
    assert result["auth_source"] == "local_git"

    # Confirm only experiments/experiment_01 was staged, no amend, no force push.
    git_cmds = [args for args, _ in fake_git.calls]
    assert ["add", "-A", "--", "experiments/experiment_01"] in git_cmds
    assert ["commit", "-m", "Add experiment_01 baseline record"] in git_cmds
    assert ["push", "origin", "experiments"] in git_cmds
    for cmd in git_cmds:
        assert "--force" not in cmd
        assert "-f" not in cmd
        assert "--force-with-lease" not in cmd
        assert "--amend" not in cmd


def test_custom_commit_message_and_branch(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_02")
    fake_git = FakeGitRunner(
        tmp_path,
        branch="feature-exp",
        exp_status="?? experiments/experiment_02/README.md\0",
        staged_after_add=["experiments/experiment_02/README.md"],
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)
    monkeypatch.setattr(pe, "resolve_github_auth", lambda: (None, "local_git"))

    result = pe.push_experiment(
        "experiment_02",
        message="Record experiment_02 cone tuning",
        branch="feature-exp",
        cwd=tmp_path,
    )

    assert result["committed"] is True
    assert result["pushed"] is True
    git_cmds = [args for args, _ in fake_git.calls]
    assert ["commit", "-m", "Record experiment_02 cone tuning"] in git_cmds
    assert ["push", "origin", "feature-exp"] in git_cmds


def test_missing_experiment_directory_and_missing_files_fail(tmp_path, monkeypatch):
    fake_git = FakeGitRunner(tmp_path)
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    # Missing experiments/experiment_01/ folder.
    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected FileNotFoundError for missing experiment dir")
    except FileNotFoundError as exc:
        assert "does not exist" in str(exc)

    # Remove each required published file one at a time and confirm rejection.
    for rel_file in pe.REQUIRED_PUBLISHED_FILES:
        exp_id = f"miss_{Path(rel_file).stem}"
        exp_dir = _make_published_experiment(tmp_path, exp_id)
        (exp_dir / rel_file).unlink()
        try:
            pe.push_experiment(exp_id, cwd=tmp_path)
            raise AssertionError(f"Expected FileNotFoundError for missing {rel_file}")
        except FileNotFoundError as exc:
            assert rel_file in str(exc)


def test_forbidden_files_inside_experiment_dir_are_rejected(tmp_path, monkeypatch):
    exp_dir = _make_published_experiment(tmp_path, "experiment_01")
    (exp_dir / "best.pt").write_bytes(b"fake-weights")
    (exp_dir / "state.db").write_bytes(b"fake-db")

    fake_git = FakeGitRunner(tmp_path)
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError for forbidden files")
    except RuntimeError as exc:
        assert "best.pt" in str(exc)
        assert "state.db" in str(exc)


def test_invalid_experiment_ids_are_rejected(tmp_path):
    for bad_id in ("", "   ", ".", "..", "../escape", "a/b", r"a\b", "exp..01"):
        try:
            pe.push_experiment(bad_id, cwd=tmp_path)
            raise AssertionError(f"Expected ValueError for invalid ID: {bad_id!r}")
        except ValueError:
            pass


def test_wrong_branch_and_non_edgenav_repo_abort(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")

    # Wrong branch (including detached HEAD).
    for wrong_branch in ("master", "HEAD"):
        monkeypatch.setattr(pe.subprocess, "run", FakeGitRunner(tmp_path, branch=wrong_branch))
        try:
            pe.push_experiment("experiment_01", branch="experiments", cwd=tmp_path)
            raise AssertionError(f"Expected RuntimeError on branch {wrong_branch}")
        except RuntimeError as exc:
            assert "expected 'experiments'" in str(exc)

    # Different repository remote URL.
    monkeypatch.setattr(
        pe.subprocess,
        "run",
        FakeGitRunner(tmp_path, remote_url="https://github.com/someone/OtherRepo.git"),
    )
    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError for non-EdgeNav remote")
    except RuntimeError as exc:
        assert "EdgeNav" in str(exc)


def test_unrelated_staged_changes_abort_before_add_or_commit(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    fake_git = FakeGitRunner(
        tmp_path,
        staged_before=["state.db", "outputs/artifacts_staging/best.pt", "results/benchmark.md"],
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError for unrelated staged changes")
    except RuntimeError as exc:
        message = str(exc)
        assert "state.db" in message
        assert "outputs/artifacts_staging/best.pt" in message
        assert "results/benchmark.md" in message

    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit", "push"} for cmd in git_cmds)


def test_no_changes_and_up_to_date_skips_commit_and_push(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    fake_git = FakeGitRunner(tmp_path, exp_status="", outgoing_commits=[])
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    result = pe.push_experiment("experiment_01", cwd=tmp_path)

    assert result["committed"] is False
    assert result["pushed"] is False
    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit", "push"} for cmd in git_cmds)


def test_single_existing_experiment_commit_pushes_without_empty_commit(tmp_path, monkeypatch, capsys):
    _make_published_experiment(tmp_path, "experiment_01")
    existing_commit = {
        "hash": "1111111222222233333334444444555555566666",
        "message": "Add experiment_01 baseline record",
        "files": [
            "experiments/experiment_01/README.md",
            "experiments/experiment_01/metadata.json",
        ],
    }
    fake_git = FakeGitRunner(tmp_path, exp_status="", outgoing_commits=[existing_commit])
    monkeypatch.setattr(pe.subprocess, "run", fake_git)
    monkeypatch.setattr(pe, "resolve_github_auth", lambda: (None, "local_git"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["push_experiment.py", "experiment_01"])

    exit_code = pe.main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Committed      : No (no new changes)" in captured.out
    assert "1111111" in captured.out
    assert "Add experiment_01 baseline record" in captured.out
    assert "Pushed         : Yes (origin experiments)" in captured.out
    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit"} for cmd in git_cmds)
    assert ["push", "origin", "experiments"] in git_cmds


def test_kaggle_secrets_auth_askpass_cleanup_and_token_redaction(tmp_path, monkeypatch, capsys):
    _make_published_experiment(tmp_path, "experiment_01")
    secret_token = "ghp_super_secret_token_987654"
    _install_fake_kaggle_secrets(monkeypatch, token=secret_token)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    observed_paths: list[Path] = []

    def inspect_askpass(args, env):
        # Verify credential helper override is per-command only and GIT_ASKPASS points to a private script.
        assert args == ["-c", "credential.helper=", "push", "origin", "experiments"]
        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert env["GCM_INTERACTIVE"] == "never"
        assert env["EDGENAV_GIT_TOKEN"] == secret_token
        askpass_file = Path(env["GIT_ASKPASS"])
        assert askpass_file.is_file()
        # Token itself must NEVER be written into the temporary askpass script.
        script_text = askpass_file.read_text(encoding="utf-8")
        assert secret_token not in script_text
        assert "EDGENAV_GIT_TOKEN" in script_text
        observed_paths.append(askpass_file)

    fake_git = FakeGitRunner(
        tmp_path,
        staged_after_add=["experiments/experiment_01/README.md"],
        push_returncode=0,
        push_stdout=f"pushed ok ({secret_token})",
        inspect_askpass=inspect_askpass,
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["push_experiment.py", "experiment_01"])
    exit_code = pe.main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Auth source    : kaggle_secrets" in captured.out
    assert "Pushed         : Yes (origin experiments)" in captured.out
    assert secret_token not in captured.out
    assert secret_token not in captured.err
    # Confirm temporary askpass script and its directory were deleted afterwards.
    assert len(observed_paths) == 1
    assert not observed_paths[0].exists()
    assert not observed_paths[0].parent.exists()


def test_push_failure_redacts_token_and_cleans_up_askpass(tmp_path, monkeypatch, capsys):
    _make_published_experiment(tmp_path, "experiment_01")
    secret_token = "ghp_fail_secret_token_111222"
    _install_fake_kaggle_secrets(monkeypatch, token=secret_token)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    observed_paths: list[Path] = []

    def inspect_askpass(_args, env):
        observed_paths.append(Path(env["GIT_ASKPASS"]))

    fake_git = FakeGitRunner(
        tmp_path,
        staged_after_add=["experiments/experiment_01/README.md"],
        push_returncode=128,
        push_stderr=f"fatal: Authentication failed for token {secret_token}",
        inspect_askpass=inspect_askpass,
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["push_experiment.py", "experiment_01"])
    exit_code = pe.main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "push succeeded" not in captured.out.lower()
    assert "Git command failed" in captured.err
    assert secret_token not in captured.err
    assert "[REDACTED]" in captured.err
    # Confirm cleanup happened even though the push failed.
    assert len(observed_paths) == 1
    assert not observed_paths[0].exists()
    assert not observed_paths[0].parent.exists()


def test_missing_kaggle_secret_inside_kaggle_fails_clearly(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    _install_fake_kaggle_secrets(monkeypatch, error=RuntimeError("secret not attached"))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    fake_git = FakeGitRunner(
        tmp_path,
        exp_status="",
        outgoing_commits=[
            {
                "hash": "aaaaaaa111111122222223333333444444455555",
                "message": "Add experiment_01 baseline record",
                "files": ["experiments/experiment_01/README.md"],
            }
        ],
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError when Kaggle secret is unavailable")
    except RuntimeError as exc:
        assert "GITHUB_TOKEN_EdgeNav_Experiments" in str(exc)
        assert "Add-ons -> Secrets" in str(exc)


def test_dry_run_validates_without_committing_pushing_or_reading_secrets(tmp_path, monkeypatch, capsys):
    _make_published_experiment(tmp_path, "experiment_01")
    fake_git = FakeGitRunner(tmp_path)
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Dry run must not resolve GitHub auth")

    monkeypatch.setattr(pe, "resolve_github_auth", fail_if_called)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["push_experiment.py", "experiment_01", "--dry-run"])

    exit_code = pe.main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Dry run        : Yes" in captured.out
    assert "Would stage and commit:" in captured.out
    assert "Would push     : origin experiments" in captured.out
    assert "no changes were staged, committed, or pushed" in captured.out.lower()
    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit", "push"} for cmd in git_cmds)


def test_remote_url_validation_accepts_only_official_github_edgenav():
    valid_urls = (
        "https://github.com/SanketHMadane/EdgeNav.git",
        "https://github.com/SanketHMadane/EdgeNav",
        "https://GITHUB.COM/SanketHMadane/edgenav.git",
        "git@github.com:SanketHMadane/EdgeNav.git",
        "git@github.com:SanketHMadane/EdgeNav",
        "ssh://git@github.com/SanketHMadane/EdgeNav.git",
    )
    for url in valid_urls:
        pe.validate_github_edgenav_remote_url(url)

    invalid_urls = (
        "",
        "not-a-url",
        "/tmp/EdgeNav",
        "file:///tmp/EdgeNav",
        "http://github.com/SanketHMadane/EdgeNav.git",
        "https://gitlab.com/SanketHMadane/EdgeNav.git",
        "https://evil-github.com/SanketHMadane/EdgeNav.git",
        "https://github.com.evil.com/SanketHMadane/EdgeNav.git",
        "git@evil.com:SanketHMadane/EdgeNav.git",
        "git@github.com:SanketHMadane/OtherRepo.git",
        "https://github.com/SanketHMadane/OtherRepo.git",
        "https://github.com/SanketHMadane/EdgeNav/extra",
        "https://github.com/EdgeNav.git",
        "https://github.com/SanketHMadane/EdgeNav.git?ref=main",
        "https://token@github.com/SanketHMadane/EdgeNav.git",
        "https://github.com/SanketHMadane/EdgeNav.git trailing",
    )
    for url in invalid_urls:
        try:
            pe.validate_github_edgenav_remote_url(url)
            raise AssertionError(f"Expected RuntimeError for invalid remote URL: {url!r}")
        except RuntimeError:
            pass


def test_unexpected_remote_host_aborts_before_retrieving_github_token(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    fake_git = FakeGitRunner(
        tmp_path,
        remote_url="https://evil-github.com/SanketHMadane/EdgeNav.git",
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    def fail_if_auth_called(*_args, **_kwargs):
        raise AssertionError("GITHUB_TOKEN must not be retrieved for an unexpected remote host")

    monkeypatch.setattr(pe, "resolve_github_auth", fail_if_auth_called)

    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError for unexpected remote host")
    except RuntimeError as exc:
        assert "unexpected host" in str(exc)
        assert "github.com" in str(exc)

    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit", "push"} for cmd in git_cmds)


def test_unrelated_outgoing_commit_aborts_before_commit_and_auth(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    unrelated_commit = {
        "hash": "deadbeef11111112222222333333344444445555",
        "message": "Edit unrelated training script",
        "files": ["scripts/train_baseline.py"],
    }
    fake_git = FakeGitRunner(
        tmp_path,
        exp_status="?? experiments/experiment_01/README.md\0",
        outgoing_commits=[unrelated_commit],
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    def fail_if_auth_called(*_args, **_kwargs):
        raise AssertionError("Auth must not be retrieved when unrelated outgoing commits exist")

    monkeypatch.setattr(pe, "resolve_github_auth", fail_if_auth_called)

    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError for unrelated outgoing commit")
    except RuntimeError as exc:
        msg = str(exc)
        assert "unrelated" in msg.lower()
        assert "deadbee" in msg
        assert "Edit unrelated training script" in msg

    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit", "push"} for cmd in git_cmds)


def test_multiple_outgoing_commits_abort_and_report_hashes_and_messages(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    commits = [
        {
            "hash": "2222222aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "message": "Second experiment_01 edit",
            "files": ["experiments/experiment_01/README.md"],
        },
        {
            "hash": "1111111bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "message": "First experiment_01 commit",
            "files": ["experiments/experiment_01/metadata.json"],
        },
    ]
    fake_git = FakeGitRunner(tmp_path, exp_status="", outgoing_commits=commits)
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError for multiple outgoing commits")
    except RuntimeError as exc:
        msg = str(exc)
        assert "2 outgoing commits" in msg
        assert "2222222" in msg and "Second experiment_01 edit" in msg
        assert "1111111" in msg and "First experiment_01 commit" in msg

    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit", "push"} for cmd in git_cmds)


def test_new_changes_with_existing_unpushed_experiment_commit_abort(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    existing_commit = {
        "hash": "3333333ccccccccccccccccccccccccccccccccc",
        "message": "Earlier experiment_01 commit",
        "files": ["experiments/experiment_01/metadata.json"],
    }
    fake_git = FakeGitRunner(
        tmp_path,
        exp_status=" M experiments/experiment_01/README.md\0",
        outgoing_commits=[existing_commit],
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError when unpushed commit already exists")
    except RuntimeError as exc:
        msg = str(exc)
        assert "3333333" in msg
        assert "Earlier experiment_01 commit" in msg

    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit", "push"} for cmd in git_cmds)


def test_missing_remote_tracking_ref_aborts_safely(tmp_path, monkeypatch):
    _make_published_experiment(tmp_path, "experiment_01")
    fake_git = FakeGitRunner(tmp_path, remote_ref_exists=False)
    monkeypatch.setattr(pe.subprocess, "run", fake_git)

    try:
        pe.push_experiment("experiment_01", cwd=tmp_path)
        raise AssertionError("Expected RuntimeError when remote tracking ref is absent")
    except RuntimeError as exc:
        assert "git fetch origin experiments" in str(exc)

    git_cmds = [args for args, _ in fake_git.calls]
    assert not any(cmd[0] in {"add", "commit", "push"} for cmd in git_cmds)


def test_push_includes_comparison_csv_and_stages_only_experiment_dir(tmp_path, monkeypatch):
    exp_dir = _make_published_experiment(tmp_path, "experiment_01")
    (exp_dir / "results" / "checkpoint_comparison.csv").write_text(
        "experiment_id,checkpoint,class_name,mAP50\nexperiment_01,best.pt,cone,0.75\n",
        encoding="utf-8",
    )
    fake_git = FakeGitRunner(
        tmp_path,
        exp_status="?? experiments/experiment_01/results/checkpoint_comparison.csv\0",
        staged_after_add=[
            "experiments/experiment_01/README.md",
            "experiments/experiment_01/metadata.json",
            "experiments/experiment_01/results/checkpoint_comparison.csv",
        ],
    )
    monkeypatch.setattr(pe.subprocess, "run", fake_git)
    monkeypatch.setattr(pe, "resolve_github_auth", lambda: (None, "local_git"))

    result = pe.push_experiment("experiment_01", cwd=tmp_path)

    assert result["committed"] is True
    assert result["pushed"] is True
    git_cmds = [args for args, _ in fake_git.calls]
    assert ["add", "-A", "--", "experiments/experiment_01"] in git_cmds
    assert ["push", "origin", "experiments"] in git_cmds


