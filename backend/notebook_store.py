import json
import os
import shutil
import uuid
from datetime import datetime, timezone


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
NOTEBOOKS_FILE = os.path.join(DATA_DIR, "notebooks.json")


def _ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(NOTEBOOKS_FILE):
        with open(NOTEBOOKS_FILE, "w") as f:
            json.dump({}, f)


def _load() -> dict:
    _ensure_dir()
    with open(NOTEBOOKS_FILE, "r") as f:
        return json.load(f)


def _save(data: dict):
    _ensure_dir()
    with open(NOTEBOOKS_FILE, "w") as f:
        json.dump(data, f, indent=2)


def create_notebook(name: str) -> dict:
    data = _load()
    notebook_id = str(uuid.uuid4())
    notebook = {
        "id": notebook_id,
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": [],
    }
    data[notebook_id] = notebook
    _save(data)
    return notebook


def list_notebooks() -> list[dict]:
    data = _load()
    return list(data.values())


def get_notebook(notebook_id: str) -> dict | None:
    data = _load()
    return data.get(notebook_id)


def add_source(notebook_id: str, filename: str):
    data = _load()
    if notebook_id in data:
        if filename not in data[notebook_id]["sources"]:
            data[notebook_id]["sources"].append(filename)
        _save(data)


def delete_notebook(notebook_id: str) -> bool:
    data = _load()
    if notebook_id not in data:
        return False
    del data[notebook_id]
    _save(data)
    # Clean up notebook data directories
    chroma_dir = os.path.join(DATA_DIR, "chroma", notebook_id)
    bm25_dir = os.path.join(DATA_DIR, "bm25", notebook_id)
    for d in [chroma_dir, bm25_dir]:
        if os.path.exists(d):
            shutil.rmtree(d)
    return True
