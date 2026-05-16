"""End-to-end tests for the Flask app in [app.py](../app.py).

Drives the full pipeline through Flask's test client — same code path the
real frontend hits. Resets the module-level ``STATE`` between tests so
they don't leak into each other.
"""

from __future__ import annotations

from pathlib import Path
import json

import pytest

import app as flask_app
import core


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    """Flask test client with a freshly cleared STATE dict."""
    for key in flask_app.STATE:
        flask_app.STATE[key] = None
    flask_app.app.config["TESTING"] = True
    return flask_app.app.test_client()


def test_index_renders(client) -> None:
    resp = client.get("/")
    assert resp.status_code == 200


def test_api_ls_lists_subdirs(client, image_tree: Path) -> None:
    resp = client.get("/api/ls", query_string={"path": str(image_tree)})
    assert resp.status_code == 200
    data = resp.get_json()
    assert set(data["entries"]) == {"junk", "sub"}
    assert data["parent"] == str(image_tree.parent)


def test_api_ls_rejects_non_dir(client, tmp_path: Path) -> None:
    f = tmp_path / "not_a_dir.txt"
    f.write_text("hi")
    resp = client.get("/api/ls", query_string={"path": str(f)})
    assert resp.status_code == 400


def test_full_pipeline(client, image_tree: Path, tmp_path: Path) -> None:
    """scan → hash → cluster → copy, in order, as the frontend does it."""
    # 1. scan
    resp = client.post("/api/scan", json={"directory": str(image_tree)})
    assert resp.status_code == 200
    scan = resp.get_json()
    assert scan["image_count"] == 6
    assert ".png" in scan["by_ext"]

    # 2. hash
    resp = client.post("/api/hash", json={"hash_size": 8})
    assert resp.status_code == 200
    hash_resp = resp.get_json()
    assert hash_resp["computed"] == 6
    assert hash_resp["failed_count"] == 0
    assert hash_resp["bits"] == 64

    # 3. cluster at generous threshold — main cluster contains all 4 dupes
    resp = client.post("/api/cluster", json={"threshold": 10})
    assert resp.status_code == 200
    cluster_resp = resp.get_json()
    assert cluster_resp["count"] >= 1
    main = max(cluster_resp["clusters"], key=len)
    assert {"a.png", "a_copy.png", "b.png", "sub/a_sub.png"} <= set(main)

    # 4. copy survivors out
    output_dir = tmp_path / "web_out"
    resp = client.post(
        "/api/copy",
        json={
            "output_directory": str(output_dir),
            "discards": ["a_copy.png", "b.png", "sub/a_sub.png"],
            "flatten": False,
        },
    )
    assert resp.status_code == 200
    copy_resp = resp.get_json()
    assert copy_resp["skipped"] == 3
    assert copy_resp["error_count"] == 0
    assert (output_dir / "a.png").is_file()
    assert not (output_dir / "a_copy.png").exists()


def test_api_hash_requires_scan_first(client) -> None:
    resp = client.post("/api/hash", json={})
    assert resp.status_code == 400


def test_api_cluster_requires_hash_first(client, image_tree: Path) -> None:
    client.post("/api/scan", json={"directory": str(image_tree)})
    resp = client.post("/api/cluster", json={"threshold": 5})
    assert resp.status_code == 400


def test_api_copy_refuses_nested_output(client, image_tree: Path) -> None:
    client.post("/api/scan", json={"directory": str(image_tree)})
    client.post("/api/hash", json={"hash_size": 8})
    resp = client.post(
        "/api/copy",
        json={"output_directory": str(image_tree / "nested"), "discards": [], "flatten": False},
    )
    assert resp.status_code == 400
    assert "inside the input" in resp.get_json()["error"]


def test_api_thumbnail_serves_jpeg(client, image_tree: Path) -> None:
    client.post("/api/scan", json={"directory": str(image_tree)})
    resp = client.get("/api/thumbnail", query_string={"path": "a.png", "px": 64})
    assert resp.status_code == 200
    assert resp.mimetype == "image/jpeg"
    # JPEG SOI marker — confirms we got an actual image back.
    assert resp.data[:2] == b"\xff\xd8"


def test_api_thumbnail_blocks_traversal(client, image_tree: Path) -> None:
    client.post("/api/scan", json={"directory": str(image_tree)})
    resp = client.get("/api/thumbnail", query_string={"path": "../etc/passwd"})
    assert resp.status_code == 403
