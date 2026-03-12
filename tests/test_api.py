import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import patch, MagicMock
from backend.main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def mock_notebook_store(tmp_path, monkeypatch):
    """Redirect storage to tmp."""
    import backend.notebook_store as ns

    test_data_dir = str(tmp_path / "data")
    import os
    test_file = os.path.join(test_data_dir, "notebooks.json")
    monkeypatch.setattr(ns, "DATA_DIR", test_data_dir)
    monkeypatch.setattr(ns, "NOTEBOOKS_FILE", test_file)


class TestAPI:
    @pytest.mark.anyio
    async def test_create_notebook(self, mock_notebook_store):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/notebooks", json={"name": "Test"})
            assert resp.status_code == 200
            data = resp.json()
            assert data["name"] == "Test"
            assert "id" in data

    @pytest.mark.anyio
    async def test_list_notebooks_empty(self, mock_notebook_store):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/notebooks")
            assert resp.status_code == 200
            assert resp.json() == []

    @pytest.mark.anyio
    async def test_create_and_list(self, mock_notebook_store):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/notebooks", json={"name": "A"})
            await client.post("/notebooks", json={"name": "B"})
            resp = await client.get("/notebooks")
            assert len(resp.json()) == 2

    @pytest.mark.anyio
    async def test_delete_notebook(self, mock_notebook_store):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            create_resp = await client.post("/notebooks", json={"name": "Del"})
            nb_id = create_resp.json()["id"]
            del_resp = await client.delete(f"/notebooks/{nb_id}")
            assert del_resp.status_code == 200

    @pytest.mark.anyio
    async def test_delete_nonexistent(self, mock_notebook_store):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.delete("/notebooks/fake-id")
            assert resp.status_code == 404

    @pytest.mark.anyio
    async def test_query_nonexistent_notebook(self, mock_notebook_store):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/notebooks/fake/query", json={"question": "hi"})
            assert resp.status_code == 404

    @pytest.mark.anyio
    async def test_upload_bad_filetype(self, mock_notebook_store):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            create_resp = await client.post("/notebooks", json={"name": "Upload"})
            nb_id = create_resp.json()["id"]
            resp = await client.post(
                f"/notebooks/{nb_id}/upload",
                files={"file": ("bad.exe", b"binary content", "application/octet-stream")},
            )
            assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_get_sources_empty(self, mock_notebook_store):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            create_resp = await client.post("/notebooks", json={"name": "Sources"})
            nb_id = create_resp.json()["id"]
            resp = await client.get(f"/notebooks/{nb_id}/sources")
            assert resp.status_code == 200
            assert resp.json()["sources"] == []
