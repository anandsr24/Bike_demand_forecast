"""Tests for Docker configuration and production container readiness."""

from __future__ import annotations

from pathlib import Path

from src.config import PROJECT_ROOT


def test_dockerfile_production_requirements() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile
    assert "USER appuser" in dockerfile
    assert "EXPOSE 8501" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "PORT" in dockerfile
    assert "0.0.0.0" in dockerfile


def test_docker_compose_and_ignore_configuration() -> None:
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "8501:8501" in compose
    assert "unless-stopped" in compose

    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".venv" in dockerignore
    assert ".git" in dockerignore
    assert "data/" not in dockerignore
    assert "models/" not in dockerignore
