"""Legacy launcher retained for direct ``python backend/app.py`` use.

The canonical ASGI entry point is ``backend.app.main:app``.
"""
from app.main import app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
