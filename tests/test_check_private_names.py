"""Exit codes and output of tools/check_private_names.py.

Each test builds a throwaway git repository and runs the real script on it.
The names here are made up; the real list is never used or stored here.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[1] / "tools" / "check_private_names.py"
NAMES = ["zorbix_q7", "flimvat", "quargle_lvt"]  # made up


def make_repo(path, files):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    for rel, text in files.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True, capture_output=True)
    return path


def run_guard(root, *, names_file=None, env_names=None, actions=False):
    env = {k: v for k, v in os.environ.items()
           if k not in ("OMNI_PRIVATE_NAMES", "OMNI_PRIVATE_NAMES_FILE", "GITHUB_ACTIONS")}
    if env_names is not None:
        env["OMNI_PRIVATE_NAMES"] = env_names
    if actions:
        env["GITHUB_ACTIONS"] = "true"
    argv = [sys.executable, "-I", str(GUARD), "--root", str(root)]
    if names_file is not None:
        argv += ["--names-file", str(names_file)]
    return subprocess.run(argv, env=env, capture_output=True, text=True)


def write_names(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def assert_no_name_printed(result):
    out = (result.stdout + result.stderr).lower()
    for name in NAMES:
        assert name not in out


@pytest.fixture
def names_file(tmp_path):
    return write_names(tmp_path / "names.txt", ["# made-up names", *NAMES])


def test_clean_tree_exits_0(tmp_path, names_file):
    repo = make_repo(tmp_path / "repo", {"a.txt": "M1 (d g s b) nmos w=1u\n"})
    result = run_guard(repo, names_file=names_file)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "clean" in result.stdout


def test_hit_exits_1_and_reports_position_not_name(tmp_path, names_file):
    repo = make_repo(tmp_path / "repo", {"a.txt": "line one\nM1 (d g s b) FLIMVAT w=1u\n"})
    result = run_guard(repo, names_file=names_file)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "a.txt:2: name at line 3" in result.stdout  # flimvat is line 3 of names.txt
    assert_no_name_printed(result)


def test_hit_in_path_masks_the_name(tmp_path):
    repo = make_repo(tmp_path / "repo", {"sub/zorbix_q7.txt": "x\n"})
    result = run_guard(repo, env_names=",".join(NAMES), actions=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "sub/<private name>.txt (path): name at entry 1" in result.stdout  # entry 1 of the secret
    errors = [l for l in result.stdout.splitlines() if l.startswith("::error ")]
    assert errors == [
        "::error title=private-name guard,file=sub/<private name>.txt::"
        "private name in the file path: name at entry 1 of the list"
    ]
    assert_no_name_printed(result)


@pytest.mark.parametrize("names", [None, "", "   ,  "], ids=["no-list", "empty-secret", "blank-secret"])
def test_missing_or_empty_secret_exits_2(tmp_path, names):
    repo = make_repo(tmp_path / "repo", {"a.txt": "clean\n"})
    result = run_guard(repo, env_names=names)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "SETUP ERROR" in result.stderr


def test_names_file_with_only_comments_exits_2(tmp_path):
    repo = make_repo(tmp_path / "repo", {"a.txt": "clean\n"})
    empty = write_names(tmp_path / "names.txt", ["# nothing here", ""])
    result = run_guard(repo, names_file=empty)
    assert result.returncode == 2, result.stdout + result.stderr


@pytest.mark.parametrize("bad", ["two words", "dash-name", "quoted'x"])
def test_invalid_entry_exits_2_without_echoing_it(tmp_path, bad):
    repo = make_repo(tmp_path / "repo", {"a.txt": "clean\n"})
    names = write_names(tmp_path / "names.txt", [NAMES[0], bad])
    result = run_guard(repo, names_file=names)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "line 2 of the name list is not a single word" in result.stderr
    assert bad not in result.stdout + result.stderr
    assert_no_name_printed(result)


def test_unreadable_names_file_exits_2(tmp_path):
    repo = make_repo(tmp_path / "repo", {"a.txt": "clean\n"})
    result = run_guard(repo, names_file=tmp_path / "missing.txt")
    assert result.returncode == 2, result.stdout + result.stderr


def test_git_error_exits_2(tmp_path, names_file):
    not_a_repo = tmp_path / "plain"
    not_a_repo.mkdir()
    result = run_guard(not_a_repo, names_file=names_file)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "git rev-parse failed" in result.stderr


def test_actions_annotations_for_hit_and_setup_error(tmp_path, names_file):
    repo = make_repo(tmp_path / "repo", {"a.txt": "ok\nquargle_lvt here\n"})
    result = run_guard(repo, names_file=names_file, actions=True)
    assert result.returncode == 1
    errors = [l for l in result.stdout.splitlines() if l.startswith("::error ")]
    assert errors == [
        "::error title=private-name guard,file=a.txt,line=2::"
        "private name at a.txt:2: name at line 4 of the list"
    ]  # one annotation although the hit is in both the working tree and the index
    assert_no_name_printed(result)

    result = run_guard(repo, env_names="", actions=True)
    assert result.returncode == 2
    errors = [l for l in result.stdout.splitlines() if l.startswith("::error ")]
    assert len(errors) == 1 and "setup error: no name list given" in errors[0]


def test_no_annotations_outside_actions(tmp_path, names_file):
    repo = make_repo(tmp_path / "repo", {"a.txt": "flimvat\n"})
    result = run_guard(repo, names_file=names_file)
    assert result.returncode == 1
    assert "::error" not in result.stdout
