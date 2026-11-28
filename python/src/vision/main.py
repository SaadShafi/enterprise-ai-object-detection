"""ASGI entry point: `uvicorn vision.main:app`."""

from vision.adapters.api.app import create_app

app = create_app()
