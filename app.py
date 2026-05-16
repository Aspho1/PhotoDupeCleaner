"""Flask backend for the PhotoDupeCleaner web UI.

Strictly local-only — the server expects to run on localhost and to be
talking to one tab in one browser session. Module-level state is fine
because there's no concurrency to worry about.

Pipeline that the frontend drives via these endpoints:

    1. /api/ls            browse-modal: list subdirectories
    2. /api/scan          walk a folder, return extension stats
    3. /api/hash          compute pHash for every image (slow step)
    4. /api/cluster       cluster at a given Hamming threshold (fast — slider drives this)
    5. /api/thumbnail     serve a resized JPEG of one image
    6. /api/copy          mirror input dir to output dir minus user-deselected dupes

All real work lives in [core.py](core.py); this file is just HTTP plumbing.
"""

from pathlib import Path
from typing import Any
import io

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

import core

# Single-user local tool — module globals are the simplest "session".
STATE: dict[str, Any] = {
    "input_dir": None,  # Path | None
    "hashes": None,  # dict[str, int] | None  — keys are POSIX-style rel paths
    "hash_size": None,  # int | None             — bit-width per side; total bits = N*N
    "paths": None,  # list[str] | None       — stable index order
    "buckets": None,  # list[list[tuple[int,int]]] | None — pairs grouped by distance
    "max_useful_threshold": None,  # int | None             — smallest T at which everything merges
}

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/ls")
def api_ls():
    """List immediate subdirectories for the browse modal.

    Query ``path`` is the directory to inspect. Empty string defaults to
    the user's home. Returns ``{path, parent, entries}`` where ``parent``
    is ``None`` at the filesystem root.
    """
    raw = request.args.get("path", "").strip()
    path = Path(raw).expanduser().resolve() if raw else Path.home()
    if not path.is_dir():
        return jsonify({"error": f"Not a directory: {path}"}), 400
    try:
        entries = sorted(
            p.name for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
    except PermissionError:
        return jsonify({"error": "Permission denied"}), 403
    parent = str(path.parent) if path.parent != path else None
    return jsonify({"path": str(path), "parent": parent, "entries": entries})


@app.route("/api/scan", methods=["POST"])
def api_scan():
    """Walk the requested directory; report counts and total bytes per extension.

    Side effect: stores the resolved input directory in ``STATE`` so
    subsequent /api/hash and /api/copy calls know what to operate on.
    """
    data = request.get_json(silent=True) or {}
    raw = (data.get("directory") or "").strip()
    if not raw:
        return jsonify({"error": "directory is required"}), 400
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        return jsonify({"error": f"Not a directory: {path}"}), 400

    by_ext = core.scan_extensions(path)

    STATE["input_dir"] = path
    # Drop any stale hashes from a previous folder.
    STATE["hashes"] = None
    STATE["hash_size"] = None

    image_count = sum(by_ext[e]["count"] for e in core.ALLOWED_EXTS if e in by_ext)
    return jsonify(
        {
            "directory": str(path),
            "by_ext": by_ext,
            "image_count": image_count,
        }
    )


@app.route("/api/hash", methods=["POST"])
def api_hash():
    """Compute pHashes for every supported image under the active input directory.

    Body: ``{"hash_size": int}`` — bits per side (default 8 → 64-bit hash).

    Slow step: parallelized over a process pool since image decode + DCT
    is CPU-bound. The frontend should show a progress indicator.
    """
    data = request.get_json(silent=True) or {}
    hash_size = int(data.get("hash_size") or 8)
    base_dir: Path | None = STATE.get("input_dir")
    if base_dir is None:
        return jsonify({"error": "scan a directory first"}), 400

    rel_files, _ = core.walk_images(base_dir)
    if not rel_files:
        return jsonify({"error": "no images found in directory"}), 400

    hashes, failed = core.compute_phashes(base_dir, rel_files, hash_size=hash_size)

    # Pre-compute the full pair-distance table up front. This is the only
    # O(n²) step in the whole pipeline; doing it once here keeps subsequent
    # /api/cluster calls cheap (a single linear sweep over a prefix of
    # buckets) so the threshold slider feels instant.
    paths = sorted(hashes.keys())
    max_bits = hash_size * hash_size
    buckets = core.build_distance_buckets(paths, hashes, max_bits)
    max_useful = core.mst_max_edge(buckets, len(paths))

    STATE["hashes"] = hashes
    STATE["hash_size"] = hash_size
    STATE["paths"] = paths
    STATE["buckets"] = buckets
    STATE["max_useful_threshold"] = max_useful
    return jsonify(
        {
            "computed": len(hashes),
            "failed_count": len(failed),
            "failed_sample": failed[:5],
            "bits": max_bits,
            "max_useful_threshold": max_useful,
        }
    )


@app.route("/api/cluster", methods=["POST"])
def api_cluster():
    """Re-cluster at the given Hamming-distance threshold.

    Reads from the pre-built ``buckets`` table — for threshold T we union
    every pair whose distance is in ``buckets[0..T]``. With path-compressed
    union-find this is effectively linear in the number of merge candidates.
    """
    data = request.get_json(silent=True) or {}
    threshold = int(data.get("threshold") or 5)
    paths: list[str] | None = STATE.get("paths")
    buckets: list[list[tuple[int, int]]] | None = STATE.get("buckets")
    if not paths or buckets is None:
        return jsonify({"error": "compute hashes first"}), 400

    clusters = core.cluster_at_threshold(paths, buckets, threshold)
    return jsonify({"clusters": clusters, "count": len(clusters)})


@app.route("/api/thumbnail")
def api_thumbnail():
    """Serve a JPEG thumbnail of one image inside the active input directory.

    PIL + pillow-heif gets us .heic for free. Browser caching is fine —
    no cache-busting needed since the same path always produces the same
    thumbnail.
    """
    rel = request.args.get("path", "")
    try:
        px = max(32, min(1024, int(request.args.get("px", 320))))
    except ValueError:
        px = 320
    base_dir: Path | None = STATE.get("input_dir")
    if base_dir is None:
        return jsonify({"error": "no active directory"}), 400
    full = core.safe_resolve_in(base_dir, rel)
    if full is None or not full.is_file():
        return jsonify({"error": "path outside input dir"}), 403

    try:
        with Image.open(full) as img:
            img.thumbnail((px, px))
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=80)
            buf.seek(0)
        resp = send_file(buf, mimetype="image/jpeg")
        resp.headers["Cache-Control"] = "public, max-age=3600"
        return resp
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/copy", methods=["POST"])
def api_copy():
    """Mirror input → output, skipping anything the user deselected.

    Body:
        output_directory : str       — absolute path; created if missing
        discards         : list[str] — rel paths (POSIX-style) to skip
        flatten          : bool      — True drops the directory tree
    """
    data = request.get_json(silent=True) or {}
    raw_out = (data.get("output_directory") or "").strip()
    if not raw_out:
        return jsonify({"error": "output_directory is required"}), 400
    output_dir = Path(raw_out).expanduser().resolve()
    discards: set[str] = set(data.get("discards") or [])
    flatten = bool(data.get("flatten"))
    base_dir: Path | None = STATE.get("input_dir")
    if base_dir is None:
        return jsonify({"error": "scan a directory first"}), 400

    try:
        summary = core.copy_with_discards(base_dir, output_dir, discards, flatten)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(summary)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
