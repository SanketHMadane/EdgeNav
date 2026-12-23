"""Commit and push one published experiment record to GitHub.

This is Step 2.5 of the EdgeNav experiment artifact persistence workflow:
    1. scripts/collect_artifacts.py   -> collect raw outputs into local staging
    2. scripts/publish_experiment.py  -> generate experiments/<id>/ docs and files
    3. scripts/push_experiment.py     -> commit and push ONLY experiments/<id>/
    4. scripts/upload_artifacts.py    -> upload checkpoints to Kaggle Dataset

The script never force-pushes, never amends commits, never modifies the user's
Git config, and never prints or stores GitHub tokens on disk.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
from typing import Any
from urllib.parse import urlsplit

# Reuse validation helpers from publish_experiment.py whether run as a script or module.
try:
    from scripts.publish_experiment import (
        DEFAULT_EXPERIMENTS_ROOT,
        PUBLISHED_FILE_MAP,
        validate_experiment_id,
    )
except ImportError:
    from publish_experiment import (  # type: ignore[no-redef]
        DEFAULT_EXPERIMENTS_ROOT,
        PUBLISHED_FILE_MAP,
        validate_experiment_id,
    )


# Default Git settings for EdgeNav experiment records.
DEFAULT_BRANCH = "experiments"
DEFAULT_REMOTE = "origin"

# Kaggle Secret label for GitHub auth, and standard local environment variable fallback.
GITHUB_TOKEN_SECRET_LABEL = "GITHUB_TOKEN_EdgeNav_Experiments"
GITHUB_TOKEN_ENV_VAR = "GITHUB_TOKEN"

# Internal env var passed only to the temporary GIT_ASKPASS subprocess.
ASKPASS_TOKEN_ENV_VAR = "EDGENAV_GIT_TOKEN"

# Files that must exist inside experiments/<experiment_id>/ before committing.
REQUIRED_PUBLISHED_FILES = (
    "README.md",
    *(rel_path.as_posix() for rel_path in PUBLISHED_FILE_MAP.values()),
)

# Files/extensions that must never be committed inside an experiment record folder.
FORBIDDEN_FILENAMES = frozenset({"state.db", "kaggle.json", ".env", "access_token"})
FORBIDDEN_SUFFIXES = frozenset({".pt", ".onnx", ".engine"})

# Official GitHub host and repository path patterns for strict origin validation.
EXPECTED_GITHUB_HOST = "github.com"
EDGENAV_HTTPS_SSH_PATH_PATTERN = re.compile(
    r"^/([A-Za-z0-9_.-]+)/EdgeNav(?:\.git)?/?$",
    re.IGNORECASE,
)
EDGENAV_SCP_REMOTE_PATTERN = re.compile(
    r"^git@github\.com:([A-Za-z0-9_.-]+)/EdgeNav(?:\.git)?/?$",
    re.IGNORECASE,
)


def build_default_commit_message(experiment_id: str) -> str:
    """Return the default commit message for an experiment record."""
    return f"Add {experiment_id} baseline record"


def redact_secrets(text: str, secrets: Sequence[str]) -> str:
    """Replace any secret values in command output with [REDACTED]."""
    sanitized = text
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


def _is_forbidden_repo_path(rel_path: str) -> bool:
    """Return True if a relative path looks like a checkpoint, secret, or DB file."""
    path = Path(rel_path)
    if path.name.lower() in FORBIDDEN_FILENAMES:
        return True
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return True
    return False


def _validate_branch_name(branch: str) -> str:
    """Make sure the requested branch name is non-empty and looks safe."""
    cleaned = branch.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned) or cleaned.startswith("-"):
        raise ValueError(f"Invalid branch name: '{branch}'.")
    return cleaned


def validate_published_experiment(
    repo_root: Path,
    experiment_id: str,
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT,
) -> tuple[Path, str]:
    """Verify experiments/<id>/ exists, has all required files, and has no forbidden files."""
    exp_dir = repo_root / experiments_root / experiment_id
    exp_rel_path = (experiments_root / experiment_id).as_posix()

    # Reject broken symlinks, missing folders, or regular files.
    if exp_dir.is_symlink() and not exp_dir.exists():
        raise NotADirectoryError(f"Experiment directory is a broken symlink: {exp_dir}.")
    if not exp_dir.exists():
        raise FileNotFoundError(
            f"Published experiment directory does not exist: {exp_dir}. "
            "Run scripts/publish_experiment.py first."
        )
    if not exp_dir.is_dir():
        raise NotADirectoryError(f"Experiment path is not a directory: {exp_dir}.")

    # Check that every required published file exists and is non-empty.
    missing_files: list[str] = []
    empty_files: list[str] = []
    for rel_file in REQUIRED_PUBLISHED_FILES:
        file_path = exp_dir / rel_file
        if not file_path.is_file():
            missing_files.append(rel_file)
            continue
        if file_path.stat().st_size == 0:
            empty_files.append(rel_file)

    errors: list[str] = []
    if missing_files:
        errors.append("Missing required file(s): " + ", ".join(missing_files))
    if empty_files:
        errors.append("Empty (0-byte) required file(s): " + ", ".join(empty_files))
    if errors:
        raise FileNotFoundError(
            f"Published experiment '{experiment_id}' is incomplete:\n"
            + "\n".join(f"  - {err}" for err in errors)
        )

    # Confirm metadata.json is valid JSON and matches this experiment ID when present.
    metadata_path = exp_dir / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse '{metadata_path}': {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Expected a JSON object in '{metadata_path}', got {type(metadata).__name__}."
        )
    recorded_id = metadata.get("experiment_id")
    if recorded_id is not None and recorded_id != experiment_id:
        raise ValueError(
            f"Metadata experiment_id mismatch in '{metadata_path}': "
            f"expected '{experiment_id}', found '{recorded_id}'."
        )

    # Block accidental checkpoints, database files, or secrets inside experiments/<id>/.
    forbidden_found: list[str] = []
    for candidate in sorted(exp_dir.rglob("*")):
        if candidate.is_dir():
            continue
        rel_candidate = candidate.relative_to(exp_dir).as_posix()
        if _is_forbidden_repo_path(rel_candidate):
            forbidden_found.append(rel_candidate)
    if forbidden_found:
        raise RuntimeError(
            f"Refusing to commit forbidden file(s) inside '{exp_rel_path}/': "
            + ", ".join(forbidden_found)
        )

    return exp_dir, exp_rel_path


def run_git(
    args: Sequence[str],
    cwd: Path,
    *,
    env: Mapping[str, str] | None = None,
    secrets_to_redact: Sequence[str] = (),
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a Git command without shell=True and redact any secrets from output."""
    # Always pass an argument list to avoid shell injection issues.
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=dict(env) if env is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )

    stdout_clean = redact_secrets(completed.stdout or "", secrets_to_redact)
    stderr_clean = redact_secrets(completed.stderr or "", secrets_to_redact)

    if check and completed.returncode != 0:
        details = "\n".join(
            part.strip() for part in (stdout_clean, stderr_clean) if part.strip()
        )
        command_text = redact_secrets("git " + " ".join(args), secrets_to_redact)
        if details:
            raise RuntimeError(
                f"Git command failed ({command_text}, exit code {completed.returncode}):\n{details}"
            )
        raise RuntimeError(
            f"Git command failed ({command_text}, exit code {completed.returncode})."
        )

    return subprocess.CompletedProcess(
        args=completed.args,
        returncode=completed.returncode,
        stdout=stdout_clean,
        stderr=stderr_clean,
    )


def validate_github_edgenav_remote_url(remote_url: str, remote: str = DEFAULT_REMOTE) -> None:
    """Confirm a remote URL uses official github.com and points to an EdgeNav repository."""
    cleaned = remote_url.strip()
    if not cleaned:
        raise RuntimeError(f"Git remote '{remote}' URL is empty or malformed.")

    # Reject URLs with internal whitespace.
    if any(ch.isspace() for ch in cleaned):
        raise RuntimeError(
            f"Remote '{remote}' URL is malformed (contains whitespace): {cleaned}"
        )

    # Allow standard SCP-style GitHub SSH remotes like git@github.com:owner/EdgeNav.git.
    scp_match = EDGENAV_SCP_REMOTE_PATTERN.match(cleaned)
    if scp_match:
        owner = scp_match.group(1)
        if owner in {".", ".."}:
            raise RuntimeError(
                f"Remote '{remote}' URL has an invalid repository owner: {cleaned}"
            )
        return

    # Otherwise require a well-formed https:// or ssh:// URL pointing to github.com.
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"https", "ssh"}:
        raise RuntimeError(
            f"Remote '{remote}' ({cleaned}) must use https:// or ssh:// on github.com "
            "(or git@github.com:<owner>/EdgeNav.git)."
        )

    # Reject query strings, fragments, or embedded credentials in HTTPS URLs.
    if parsed.query or parsed.fragment:
        raise RuntimeError(
            f"Remote '{remote}' URL is malformed (unexpected query or fragment): {cleaned}"
        )
    if scheme == "https" and (parsed.username or parsed.password):
        raise RuntimeError(
            f"Remote '{remote}' URL must not embed credentials."
        )

    # Require exact match on official github.com host (rejects spoofs like evil-github.com).
    hostname = parsed.hostname
    if hostname is None or hostname.lower() != EXPECTED_GITHUB_HOST:
        raise RuntimeError(
            f"Remote '{remote}' ({cleaned}) uses unexpected host '{hostname or ''}'. "
            f"Only '{EXPECTED_GITHUB_HOST}' is allowed."
        )

    # Require a valid /<owner>/EdgeNav(.git) path with no extra segments.
    path_match = EDGENAV_HTTPS_SSH_PATH_PATTERN.match(parsed.path)
    if not path_match or path_match.group(1) in {".", ".."}:
        raise RuntimeError(
            f"Remote '{remote}' ({cleaned}) does not point to an EdgeNav repository "
            "at '<owner>/EdgeNav'."
        )


def verify_edgenav_repo(cwd: Path, expected_branch: str, remote: str = DEFAULT_REMOTE) -> Path:
    """Confirm cwd is inside the EdgeNav Git repository on the requested branch."""
    # Verify this directory belongs to a Git working tree.
    toplevel_result = run_git(["rev-parse", "--show-toplevel"], cwd=cwd, check=False)
    if toplevel_result.returncode != 0:
        raise RuntimeError(
            f"Current directory '{cwd}' is not inside a Git repository."
        )
    repo_root = Path(toplevel_result.stdout.strip()).resolve()

    # Verify the origin remote exists and strictly points to github.com/.../EdgeNav.
    remote_result = run_git(["remote", "get-url", remote], cwd=repo_root, check=False)
    if remote_result.returncode != 0:
        raise RuntimeError(
            f"Git remote '{remote}' is not configured in '{repo_root}'."
        )
    validate_github_edgenav_remote_url(remote_result.stdout.strip(), remote=remote)

    # Confirm the checked-out branch matches the requested target branch.
    branch_result = run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    current_branch = branch_result.stdout.strip()
    if current_branch != expected_branch:
        raise RuntimeError(
            f"Current branch is '{current_branch}', expected '{expected_branch}'. "
            f"Switch to '{expected_branch}' or pass --branch {current_branch}."
        )

    return repo_root


def get_staged_paths(repo_root: Path) -> list[str]:
    """Return all file paths currently staged in the Git index."""
    result = run_git(["diff", "--cached", "--name-only", "-z"], cwd=repo_root)
    return [entry for entry in result.stdout.split("\0") if entry]


def verify_no_unrelated_staged_changes(repo_root: Path, exp_rel_path: str) -> None:
    """Abort if anything outside experiments/<experiment_id>/ is already staged."""
    allowed_prefix = f"{exp_rel_path}/"
    staged_paths = get_staged_paths(repo_root)
    unrelated = [path for path in staged_paths if not path.startswith(allowed_prefix)]
    if unrelated:
        listing = "\n".join(f"  - {path}" for path in unrelated)
        raise RuntimeError(
            f"Unrelated changes are already staged outside '{allowed_prefix}':\n{listing}\n"
            "Unstage them before running push_experiment.py so they are not committed by mistake."
        )


def get_experiment_status_entries(repo_root: Path, exp_rel_path: str) -> list[str]:
    """List pending (staged, modified, deleted, or untracked) entries under experiments/<id>/."""
    result = run_git(
        ["status", "--porcelain", "-z", "-uall", "--", exp_rel_path],
        cwd=repo_root,
    )
    entries: list[str] = []
    tokens = result.stdout.split("\0")
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token:
            index += 1
            continue
        # Porcelain -z entries look like "XY path"; renames/copies include a second path.
        status_code = token[:2]
        path_text = token[3:]
        entries.append(f"{status_code} {path_text}")
        if "R" in status_code or "C" in status_code:
            index += 2
        else:
            index += 1
    return entries


def get_unpushed_commit_count(
    repo_root: Path,
    branch: str,
    remote: str = DEFAULT_REMOTE,
) -> int | None:
    """Return how many local commits are ahead of origin/<branch>, or None if unknown."""
    remote_ref = f"refs/remotes/{remote}/{branch}"
    exists_result = run_git(
        ["rev-parse", "--verify", "--quiet", remote_ref],
        cwd=repo_root,
        check=False,
    )
    if exists_result.returncode != 0:
        return None

    count_result = run_git(
        ["rev-list", "--count", f"{remote}/{branch}..HEAD"],
        cwd=repo_root,
    )
    raw_count = count_result.stdout.strip()
    return int(raw_count) if raw_count.isdigit() else None


def get_outgoing_commits(
    repo_root: Path,
    branch: str,
    remote: str = DEFAULT_REMOTE,
) -> list[dict[str, Any]] | None:
    """Inspect local commits ahead of origin/<branch>, including files touched."""
    # Check whether the local remote-tracking ref exists so we can compare safely.
    remote_ref = f"refs/remotes/{remote}/{branch}"
    exists_result = run_git(
        ["rev-parse", "--verify", "--quiet", remote_ref],
        cwd=repo_root,
        check=False,
    )
    if exists_result.returncode != 0:
        return None

    # Read each outgoing commit hash and subject line using control separators.
    log_result = run_git(
        ["log", "--format=%H%x1f%s%x1e", f"{remote}/{branch}..HEAD"],
        cwd=repo_root,
    )
    commits: list[dict[str, Any]] = []
    for record in log_result.stdout.split("\x1e"):
        cleaned = record.strip("\r\n")
        if not cleaned:
            continue
        commit_hash, _, subject = cleaned.partition("\x1f")
        commit_hash = commit_hash.strip()
        if not commit_hash:
            continue

        # Collect the file paths modified by this commit.
        files_result = run_git(
            ["show", "--name-only", "--pretty=format:", "-z", commit_hash],
            cwd=repo_root,
        )
        changed_files = [path for path in files_result.stdout.split("\0") if path]
        commits.append(
            {
                "hash": commit_hash,
                "short_hash": commit_hash[:7],
                "message": subject.strip(),
                "files": changed_files,
            }
        )
    return commits


def format_outgoing_commits(commits: Sequence[dict[str, Any]]) -> str:
    """Format outgoing commit hashes and messages for user-facing output."""
    lines: list[str] = []
    for commit in commits:
        lines.append(f"  - {commit['short_hash']} ({commit['hash']}): {commit['message']}")
    return "\n".join(lines)


def _find_unexpected_outgoing_commits(
    commits: Sequence[dict[str, Any]],
    exp_rel_path: str,
) -> list[dict[str, Any]]:
    """Return outgoing commits that touch unrelated files or are empty."""
    allowed_prefix = f"{exp_rel_path}/"
    unexpected: list[dict[str, Any]] = []
    for commit in commits:
        files = commit["files"]
        if not files or any(
            not path.startswith(allowed_prefix) or _is_forbidden_repo_path(path)
            for path in files
        ):
            unexpected.append(commit)
    return unexpected


def verify_outgoing_commits_safe(
    commits: Sequence[dict[str, Any]] | None,
    exp_rel_path: str,
    branch: str,
    remote: str = DEFAULT_REMOTE,
) -> None:
    """Abort safely if outgoing commits cannot be verified or go beyond this experiment."""
    # Refuse blind pushes when we cannot compare against origin/<branch>.
    if commits is None:
        raise RuntimeError(
            f"Cannot inspect outgoing commits because '{remote}/{branch}' is not available locally. "
            f"Run 'git fetch {remote} {branch}' before retrying."
        )

    if not commits:
        return

    # Flag any commit touching files outside experiments/<experiment_id>/ or empty commits.
    unexpected = _find_unexpected_outgoing_commits(commits, exp_rel_path)
    if unexpected:
        raise RuntimeError(
            "Aborting push: found outgoing commit(s) unrelated to "
            f"'{exp_rel_path}/':\n{format_outgoing_commits(commits)}\n"
            "Review or push those commits separately before running push_experiment.py."
        )

    # Also block pushing multiple commits beyond the single intended experiment commit.
    if len(commits) > 1:
        raise RuntimeError(
            f"Aborting push: found {len(commits)} outgoing commits ahead of "
            f"'{remote}/{branch}' (expected at most 1 commit for '{exp_rel_path}/'):\n"
            f"{format_outgoing_commits(commits)}\n"
            "Review or push the extra commits separately before running push_experiment.py."
        )


def _load_kaggle_github_token() -> tuple[str | None, str]:
    """Read the GitHub token secret from Kaggle Secrets if running inside a Kaggle Notebook."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except ImportError:
        # Outside Kaggle Notebooks, fall back cleanly to env var or local Git auth.
        return None, "not_in_kaggle"

    try:
        token = UserSecretsClient().get_secret(GITHUB_TOKEN_SECRET_LABEL)
    except Exception:
        # Inside Kaggle, signal clearly that the required secret is unavailable.
        return None, "secret_unavailable"

    if isinstance(token, str) and token.strip():
        return token.strip(), "kaggle_secrets"
    return None, "secret_unavailable"


def resolve_github_auth(
    base_env: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    """Resolve an optional GitHub token and report which auth source will be used."""
    env = os.environ if base_env is None else base_env

    # 1. Prefer an explicit GITHUB_TOKEN environment variable when provided.
    env_token = env.get(GITHUB_TOKEN_ENV_VAR, "").strip()
    if env_token:
        return env_token, "env"

    # 2. In Kaggle Notebooks, require GITHUB_TOKEN_EdgeNav_Experiments from Kaggle Secrets (no prompts).
    secret_token, status = _load_kaggle_github_token()
    if secret_token:
        return secret_token, "kaggle_secrets"
    if status == "secret_unavailable":
        raise RuntimeError(
            f"Kaggle Secret '{GITHUB_TOKEN_SECRET_LABEL}' is unavailable or empty.\n"
            "Add your GitHub token under Add-ons -> Secrets in your Kaggle Notebook "
            f"with label '{GITHUB_TOKEN_SECRET_LABEL}' and attach it to this notebook."
        )

    # 3. Outside Kaggle, allow the user's existing local Git authentication.
    return None, "local_git"


@contextmanager
def temporary_git_askpass(
    token: str | None,
    base_env: Mapping[str, str] | None = None,
) -> Iterator[tuple[dict[str, str], list[str]]]:
    """Provide a secure temporary GIT_ASKPASS helper and clean it up afterwards."""
    # Always copy the environment so global os.environ stays unchanged.
    child_env = dict(os.environ if base_env is None else base_env)
    child_env["GIT_TERMINAL_PROMPT"] = "0"
    child_env["GCM_INTERACTIVE"] = "never"

    # When using local Git auth, no temporary askpass file is needed.
    if not token:
        yield child_env, []
        return

    # Create a private temp directory for the askpass helper script (token is NOT written to disk).
    temp_dir = Path(tempfile.mkdtemp(prefix="edgenav-git-askpass-"))
    askpass_path = temp_dir / "askpass.sh"
    try:
        os.chmod(temp_dir, stat.S_IRWXU)
        askpass_script = (
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "    *Username*|*username*) printf '%s\\n' 'x-access-token' ;;\n"
            f"    *Password*|*password*) printf '%s\\n' \"${ASKPASS_TOKEN_ENV_VAR}\" ;;\n"
            "    *) printf '\\n' ;;\n"
            "esac\n"
        )
        askpass_path.write_text(askpass_script, encoding="utf-8")
        os.chmod(askpass_path, stat.S_IRWXU)

        # Pass the token strictly through the subprocess environment.
        child_env["GIT_ASKPASS"] = str(askpass_path)
        child_env[ASKPASS_TOKEN_ENV_VAR] = token
        yield child_env, [token]
    finally:
        # Always remove the temporary askpass script and directory, even on errors.
        if askpass_path.exists():
            askpass_path.unlink()
        if temp_dir.exists():
            temp_dir.rmdir()


def push_experiment(
    experiment_id: str,
    *,
    message: str | None = None,
    branch: str = DEFAULT_BRANCH,
    remote: str = DEFAULT_REMOTE,
    dry_run: bool = False,
    cwd: Path | None = None,
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT,
) -> dict[str, Any]:
    """Validate, stage, commit, and push one published experiment record."""
    # Step 1: Validate CLI inputs and verify we are in the EdgeNav repo on the target branch.
    validated_id = validate_experiment_id(experiment_id)
    validated_branch = _validate_branch_name(branch)
    commit_message = (
        message.strip() if message is not None else build_default_commit_message(validated_id)
    )
    if not commit_message:
        raise ValueError("Commit message must not be empty.")

    work_dir = (cwd or Path.cwd()).resolve()
    repo_root = verify_edgenav_repo(work_dir, expected_branch=validated_branch, remote=remote)

    # Step 2: Validate the published experiment record and block forbidden files.
    exp_dir, exp_rel_path = validate_published_experiment(
        repo_root=repo_root,
        experiment_id=validated_id,
        experiments_root=experiments_root,
    )

    # Step 3: Refuse to continue if unrelated files are already staged in Git.
    verify_no_unrelated_staged_changes(repo_root, exp_rel_path)

    # Step 4: Inspect experiment changes and local commits ahead of origin/<branch>.
    status_entries = get_experiment_status_entries(repo_root, exp_rel_path)
    outgoing_before = get_outgoing_commits(repo_root, validated_branch, remote=remote)
    has_changes_to_commit = bool(status_entries)
    needs_push = has_changes_to_commit or bool(outgoing_before)

    # Stop early before staging/committing/auth if unrelated or extra commits exist.
    verify_outgoing_commits_safe(
        outgoing_before,
        exp_rel_path=exp_rel_path,
        branch=validated_branch,
        remote=remote,
    )
    if has_changes_to_commit and outgoing_before:
        raise RuntimeError(
            f"Aborting commit: branch '{validated_branch}' already has an unpushed commit "
            f"ahead of '{remote}/{validated_branch}':\n{format_outgoing_commits(outgoing_before)}\n"
            "Push or review that commit before committing new changes."
        )

    result: dict[str, Any] = {
        "experiment_id": validated_id,
        "experiment_path": exp_rel_path,
        "experiment_dir": exp_dir,
        "branch": validated_branch,
        "remote": remote,
        "commit_message": commit_message,
        "dry_run": dry_run,
        "status_entries": status_entries,
        "outgoing_commits": outgoing_before or [],
        "committed": False,
        "pushed": False,
        "auth_source": None,
    }

    # Stop early without touching Git when --dry-run is enabled.
    if dry_run:
        return result

    # Nothing new to commit and nothing ahead to push: finish cleanly without empty commits.
    if not needs_push:
        return result

    # Step 5: Stage and commit ONLY experiments/<experiment_id>/ if there are changes.
    if has_changes_to_commit:
        run_git(["add", "-A", "--", exp_rel_path], cwd=repo_root)

        # Double-check the staged list before committing to prevent accidental leaks.
        staged_after_add = get_staged_paths(repo_root)
        allowed_prefix = f"{exp_rel_path}/"
        for staged_path in staged_after_add:
            if not staged_path.startswith(allowed_prefix):
                raise RuntimeError(
                    f"Aborting commit: unexpected staged file outside '{allowed_prefix}': {staged_path}"
                )
            if _is_forbidden_repo_path(staged_path):
                raise RuntimeError(
                    f"Aborting commit: forbidden file staged: {staged_path}"
                )

        if staged_after_add:
            run_git(["commit", "-m", commit_message], cwd=repo_root)
            result["committed"] = True

    # Re-inspect outgoing commits right before retrieving auth and pushing.
    outgoing_after = get_outgoing_commits(repo_root, validated_branch, remote=remote)
    verify_outgoing_commits_safe(
        outgoing_after,
        exp_rel_path=exp_rel_path,
        branch=validated_branch,
        remote=remote,
    )
    result["outgoing_commits"] = outgoing_after or []
    if not outgoing_after:
        return result

    # Step 6: Resolve GitHub auth and push the branch without force or amending.
    token, auth_source = resolve_github_auth()
    result["auth_source"] = auth_source

    with temporary_git_askpass(token) as (push_env, secrets_to_redact):
        # When using a token, disable credential helpers for this single command so
        # Git uses our temporary GIT_ASKPASS helper without altering saved Git config.
        push_args = (
            ["-c", "credential.helper=", "push", remote, validated_branch]
            if token
            else ["push", remote, validated_branch]
        )
        run_git(
            push_args,
            cwd=repo_root,
            env=push_env,
            secrets_to_redact=secrets_to_redact,
        )

    result["pushed"] = True
    return result


def print_summary(result: dict[str, Any]) -> None:
    """Print a clear summary of what was validated, committed, and pushed."""
    print(f"Experiment ID  : {result['experiment_id']}")
    print(f"Experiment dir : {result['experiment_path']}/")
    print(f"Target remote  : {result['remote']}")
    print(f"Target branch  : {result['branch']}")
    print(f"Commit message : {result['commit_message']}")
    print(f"Dry run        : {'Yes' if result['dry_run'] else 'No'}")

    outgoing_commits = result["outgoing_commits"]
    if outgoing_commits:
        print("Outgoing commits:")
        print(format_outgoing_commits(outgoing_commits))

    if result["dry_run"]:
        if result["status_entries"]:
            print("Would stage and commit:")
            for entry in result["status_entries"]:
                print(f"  - {entry}")
        else:
            print("Would skip commit: no changes under this experiment directory.")

        if result["status_entries"] or outgoing_commits:
            print(f"Would push     : {result['remote']} {result['branch']}")
        else:
            print("Would skip push: branch is already up to date.")
        print("Result         : Dry run completed; no changes were staged, committed, or pushed.")
        return

    print(f"Committed      : {'Yes' if result['committed'] else 'No (no new changes)'}")
    if result["pushed"]:
        print(f"Auth source    : {result['auth_source']}")
        print(f"Pushed         : Yes ({result['remote']} {result['branch']})")
        print("Result         : Experiment record push succeeded.")
    else:
        print("Pushed         : No (already up to date)")
        print("Result         : Nothing to commit or push.")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for committing and pushing an experiment record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment_id",
        help="Published experiment identifier to commit and push (e.g., experiment_01).",
    )
    parser.add_argument(
        "--message",
        type=str,
        default=None,
        help="Custom Git commit message (default: 'Add <experiment_id> baseline record').",
    )
    parser.add_argument(
        "--branch",
        type=str,
        default=DEFAULT_BRANCH,
        help=f"Target Git branch to commit and push (default: {DEFAULT_BRANCH}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and display what would happen without committing or pushing.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the experiment pusher CLI and route errors cleanly to stderr."""
    args = parse_args()
    try:
        result = push_experiment(
            experiment_id=args.experiment_id,
            message=args.message,
            branch=args.branch,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        detail = exc.strerror or str(exc)
        if exc.filename:
            print(f"Error: Filesystem error for '{exc.filename}': {detail}", file=sys.stderr)
        else:
            print(f"Error: Filesystem error: {detail}", file=sys.stderr)
        return 1

    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
