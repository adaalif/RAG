import json
import os
import tempfile
import pytest
from backend.notebook_store import (
    create_notebook,
    list_notebooks,
    get_notebook,
    add_source,
    delete_notebook,
    _save,
    _load,
    NOTEBOOKS_FILE,
    DATA_DIR,
)


@pytest.fixture(autouse=True)
def clean_store(tmp_path, monkeypatch):
    """Redirect notebook store to a temp directory for each test."""
    import backend.notebook_store as ns

    test_data_dir = str(tmp_path / "data")
    test_file = os.path.join(test_data_dir, "notebooks.json")
    monkeypatch.setattr(ns, "DATA_DIR", test_data_dir)
    monkeypatch.setattr(ns, "NOTEBOOKS_FILE", test_file)
    yield


class TestNotebookStore:
    def test_create_notebook(self):
        nb = create_notebook("Test Notebook")
        assert nb["name"] == "Test Notebook"
        assert "id" in nb
        assert "created_at" in nb
        assert nb["sources"] == []

    def test_list_notebooks(self):
        create_notebook("A")
        create_notebook("B")
        nbs = list_notebooks()
        assert len(nbs) == 2
        names = {nb["name"] for nb in nbs}
        assert names == {"A", "B"}

    def test_get_notebook(self):
        nb = create_notebook("Lookup")
        result = get_notebook(nb["id"])
        assert result is not None
        assert result["name"] == "Lookup"

    def test_get_notebook_not_found(self):
        result = get_notebook("nonexistent-id")
        assert result is None

    def test_add_source(self):
        nb = create_notebook("Sources")
        add_source(nb["id"], "doc.pdf")
        add_source(nb["id"], "doc.pdf")  # duplicate, should not add twice
        result = get_notebook(nb["id"])
        assert result["sources"] == ["doc.pdf"]

    def test_delete_notebook(self):
        nb = create_notebook("ToDelete")
        assert delete_notebook(nb["id"]) is True
        assert get_notebook(nb["id"]) is None

    def test_delete_notebook_not_found(self):
        assert delete_notebook("nonexistent") is False
