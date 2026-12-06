"""Security, dependency hygiene, network-isolation, and zero-secrets tests."""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_ML_PACKAGES = frozenset(
    {
        "torch",
        "tensorflow",
        "keras",
        "sentence-transformers",
        "sentence_transformers",
        "transformers",
        "jax",
        "llama-index",
        "llama_index",
        "langchain",
    }
)

FORBIDDEN_NETWORK_MODULES = frozenset(
    {
        "httpx",
        "requests",
        "urllib.request",
        "urllib3",
        "aiohttp",
        "google.generativeai",
        "google.genai",
        "openai",
        "anthropic",
    }
)

# Built dynamically to avoid self-matching inside this test file.
_GOOGLE_KEY_REGEX = re.compile("AI" + r"za[0-9A-Za-z_-]{33,}")
_NONEMPTY_KEY_ASSIGN_REGEX = re.compile(
    r"""GEMINI_API_KEY[ \t]*[:=][ \t]*['"]?[A-Za-z0-9_-]{12,}['"]?"""
)


def _iter_python_files(*subdirs: str) -> list[Path]:
    files: list[Path] = []
    for sub in subdirs:
        root = REPO_ROOT / sub
        if root.is_dir():
            files.extend(sorted(root.rglob("*.py")))
    return files


def _extract_imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    return imported


def test_forbidden_ml_packages_absent_from_manifests_and_imports() -> None:
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    for pkg in FORBIDDEN_ML_PACKAGES:
        assert pkg not in pyproject_text, f"Forbidden ML package {pkg!r} found in pyproject.toml"

    lock_path = REPO_ROOT / "uv.lock"
    if lock_path.is_file():
        lock_text = lock_path.read_text(encoding="utf-8").lower()
        for pkg in FORBIDDEN_ML_PACKAGES:
            assert not re.search(rf'name\s*=\s*"{re.escape(pkg)}"', lock_text), (
                f"Forbidden ML package {pkg!r} found in uv.lock"
            )

    for py_file in _iter_python_files("packages", "services", "benchmarks", "tests"):
        for mod in _extract_imported_modules(py_file):
            top = mod.split(".")[0]
            assert top not in FORBIDDEN_ML_PACKAGES, (
                f"Forbidden ML import {mod!r} in {py_file.relative_to(REPO_ROOT)}"
            )


def test_offline_packages_make_zero_network_imports() -> None:
    for py_file in _iter_python_files("packages"):
        for mod in _extract_imported_modules(py_file):
            assert mod not in FORBIDDEN_NETWORK_MODULES, (
                f"Forbidden network import {mod!r} in {py_file.relative_to(REPO_ROOT)}"
            )
            top = mod.split(".")[0]
            assert top not in {"httpx", "requests", "urllib3", "aiohttp", "openai", "anthropic"}, (
                f"Forbidden network top-level import {mod!r} in {py_file.relative_to(REPO_ROOT)}"
            )


def test_contracts_has_zero_internal_imports() -> None:
    for py_file in _iter_python_files("packages/contracts"):
        for mod in _extract_imported_modules(py_file):
            assert not mod.startswith(
                ("packages.corpus", "packages.engines", "packages.evals", "services")
            ), f"packages/contracts must have zero internal deps, found {mod!r}"


def test_no_env_files_and_no_hardcoded_secrets() -> None:
    for env_path in REPO_ROOT.rglob(".env*"):
        if ".venv" in env_path.parts or "node_modules" in env_path.parts:
            continue
        assert env_path.name == ".env.example", (
            f"Secret/env file {env_path.relative_to(REPO_ROOT)} must not exist in repository"
        )

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert not _NONEMPTY_KEY_ASSIGN_REGEX.search(env_example)

    scan_roots = ("packages", "services", "evals", "apps/web/src", "benchmarks")
    for sub in scan_roots:
        root = REPO_ROOT / sub
        if not root.is_dir():
            continue
        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file() or file_path.suffix not in {
                ".py",
                ".json",
                ".ts",
                ".tsx",
                ".js",
                ".md",
                ".yml",
                ".yaml",
            }:
                continue
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            assert not _GOOGLE_KEY_REGEX.search(content), (
                f"Potential Google API key literal found in {file_path.relative_to(REPO_ROOT)}"
            )
            assert not _NONEMPTY_KEY_ASSIGN_REGEX.search(content), (
                f"Non-empty GEMINI_API_KEY assignment in {file_path.relative_to(REPO_ROOT)}"
            )


def test_gemini_client_uses_header_auth_never_query_params() -> None:
    gemini_path = REPO_ROOT / "services" / "api" / "gemini_client.py"
    source = gemini_path.read_text(encoding="utf-8")
    assert '"x-goog-api-key"' in source or "'x-goog-api-key'" in source
    assert "?key=" not in source
    assert "&key=" not in source
    assert "params=" not in source
