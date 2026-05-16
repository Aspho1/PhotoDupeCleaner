"""Flask backend for the PhotoDupeCleaner web UI.

This is a strictly local-only tool — the server expects to run on
localhost and to be talking to one tab in one browser session. That's
why module-level state is fine: there's no concurrency to worry about.

Pipeline that the frontend drives via these endpoints:

    1. /api/ls            browse-modal: list subdirectories
    2. /api/scan          walk a folder, return extension stats
    3. /api/hash          compute pHash for every image (slow step)
    4. /api/cluster       cluster at a given Hamming threshold (fast — slider drives this)
    5. /api/thumbnail     serve a resized JPEG of one image
    6. /api/copy          mirror input dir to output dir minus user-deselected dupes
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import io
import shutil

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image
import imagehash
from pillow_heif import register_heif_opener

register_heif_opener()

ALLOWED_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

# Single-user local tool — module globals are the simplest "session".
STATE: Dict[str, Any] = {
    "input_dir": None,              # Path | None
    "hashes": None,                 # Dict[str, int] | None  — keys are POSIX-style rel paths
    "hash_size": None,              # int | None  — bit-width per side; total bits = N*N
    "paths": None,                  # List[str] | None       — stable index order
    "buckets": None,                # List[List[Tuple[int,int]]] | None  — pairs grouped by distance
    "max_useful_threshold": None,   # int | None             — smallest T at which everything merges
}

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class UnionFind:
    """Standard rank+path-compression union-find. n_components() is O(n)."""

    def __init__(self, n: int) -> None:
        self.parent: List[int] = list(range(n))
        self.rank: List[int] = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def _build_distance_buckets(
    paths: List[str], hashes: Dict[str, int], max_bits: int
) -> List[List[Tuple[int, int]]]:
    """O(n²) one-time pass: bucket every pair by exact Hamming distance.

    ``buckets[d]`` is the list of ``(i, j)`` index pairs whose hashes differ in
    exactly ``d`` bits. Iterating ``buckets[0..threshold]`` gives every pair
    we want to include at a given threshold — no recomputation per slider tick.
    """
    n = len(paths)
    hs = [hashes[p] for p in paths]
    buckets: List[List[Tuple[int, int]]] = [[] for _ in range(max_bits + 1)]
    for i in range(n):
        hi = hs[i]
        for j in range(i + 1, n):
            d = (hi ^ hs[j]).bit_count()
            buckets[d].append((i, j))
    return buckets


def _mst_max_edge(buckets: List[List[Tuple[int, int]]], n: int) -> int:
    """Kruskal's MST trick: smallest threshold at which all n nodes merge.

    Beyond this threshold, raising the slider further can't change clusters
    — every image is already in one big component. So this is the natural
    max value for the slider.
    """
    if n <= 1:
        return 0
    uf = UnionFind(n)
    needed = n - 1
    done = 0
    for d, bucket in enumerate(buckets):
        for i, j in bucket:
            if uf.union(i, j):
                done += 1
                if done == needed:
                    return d
    return len(buckets) - 1


def _safe_resolve_in(base: Path, rel: str) -> Optional[Path]:
    """Return ``base / rel`` resolved, but only if it still lives inside ``base``.

    Guards against ``../`` path-traversal on the thumbnail endpoint — even
    on localhost we shouldn't serve arbitrary filesystem reads on demand.
    """
    full = (base / rel).resolve()
    try:
        full.relative_to(base.resolve())
    except ValueError:
        return None
    return full


def _phash_one(args: Tuple[Path, Path, int]) -> Tuple[str, Optional[int]]:
    """Worker for the hash pool. Returns ``(rel_path_str, hash_or_None)``.

    Stores the hash as a plain ``int`` so the cluster step can use
    ``(a ^ b).bit_count()`` directly instead of paying for the
    ``imagehash.ImageHash`` subtraction overhead per pair.
    """
    base_dir, rel_path, hash_size = args
    try:
        with Image.open(base_dir / rel_path) as img:
            h = imagehash.phash(img, hash_size=hash_size)
        return (rel_path.as_posix(), int(str(h), 16))
    except Exception:
        return (rel_path.as_posix(), None)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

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
            p.name for p in path.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
    except PermissionError:
        return jsonify({"error": "Permission denied"}), 403
    parent = str(path.parent) if path.parent != path else None
    return jsonify({"path": str(path), "parent": parent, "entries": entries})


@app.route("/api/scan", methods=["POST"])
def api_scan():
    """Walk the requested directory; report counts and total bytes per extension.

    Side effect: stores the resolved input directory in ``STATE`` so subsequent
    /api/hash and /api/copy calls know what to operate on.
    """
    data = request.get_json(silent=True) or {}
    raw = (data.get("directory") or "").strip()
    if not raw:
        return jsonify({"error": "directory is required"}), 400
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        return jsonify({"error": f"Not a directory: {path}"}), 400

    by_ext: Dict[str, Dict[str, int]] = defaultdict(lambda: {"count": 0, "bytes": 0})
    for p in path.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower() or "(no ext)"
        by_ext[ext]["count"] += 1
        try:
            by_ext[ext]["bytes"] += p.stat().st_size
        except OSError:
            pass

    STATE["input_dir"] = path
    # Drop any stale hashes from a previous folder.
    STATE["hashes"] = None
    STATE["hash_size"] = None

    image_count = sum(by_ext[e]["count"] for e in ALLOWED_EXTS if e in by_ext)
    return jsonify({
        "directory": str(path),
        "by_ext": {k: dict(v) for k, v in by_ext.items()},
        "image_count": image_count,
    })


@app.route("/api/hash", methods=["POST"])
def api_hash():
    """Compute pHashes for every supported image under the active input directory.

    Body: ``{"hash_size": int}`` — bits per side (default 8 → 64-bit hash).

    This is the slow step. Parallelized over a ProcessPoolExecutor since
    image decode + DCT is CPU-bound. The frontend should show a progress
    indicator while this runs.
    """
    data = request.get_json(silent=True) or {}
    hash_size = int(data.get("hash_size") or 8)
    base_dir: Optional[Path] = STATE.get("input_dir")  # type: ignore[assignment]
    if base_dir is None:
        return jsonify({"error": "scan a directory first"}), 400

    rel_files: List[Path] = [
        p.relative_to(base_dir)
        for p in base_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS
    ]
    if not rel_files:
        return jsonify({"error": "no images found in directory"}), 400

    args = [(base_dir, rel, hash_size) for rel in rel_files]
    hashes: Dict[str, int] = {}
    failed: List[str] = []
    with ProcessPoolExecutor() as ex:
        for rel_str, h in ex.map(_phash_one, args, chunksize=16):
            if h is None:
                failed.append(rel_str)
            else:
                hashes[rel_str] = h

    # Pre-compute the full pair-distance table up front. This is the only
    # O(n²) step in the whole pipeline; doing it once here keeps subsequent
    # /api/cluster calls cheap (a single linear sweep over a prefix of
    # buckets) so the threshold slider feels instant.
    paths = sorted(hashes.keys())
    max_bits = hash_size * hash_size
    buckets = _build_distance_buckets(paths, hashes, max_bits)
    max_useful = _mst_max_edge(buckets, len(paths))

    STATE["hashes"] = hashes
    STATE["hash_size"] = hash_size
    STATE["paths"] = paths
    STATE["buckets"] = buckets
    STATE["max_useful_threshold"] = max_useful
    return jsonify({
        "computed": len(hashes),
        "failed_count": len(failed),
        "failed_sample": failed[:5],
        "bits": max_bits,
        "max_useful_threshold": max_useful,
    })


@app.route("/api/cluster", methods=["POST"])
def api_cluster():
    """Re-cluster at the given Hamming-distance threshold.

    Reads from the pre-built ``buckets`` table — for threshold T we union
    every pair whose distance is in ``buckets[0..T]``. With path-compressed
    union-find this is effectively linear in the number of merge candidates.
    """
    data = request.get_json(silent=True) or {}
    threshold = int(data.get("threshold") or 5)
    paths: Optional[List[str]] = STATE.get("paths")  # type: ignore[assignment]
    buckets: Optional[List[List[Tuple[int, int]]]] = STATE.get("buckets")  # type: ignore[assignment]
    if not paths or buckets is None:
        return jsonify({"error": "compute hashes first"}), 400

    threshold = max(0, min(threshold, len(buckets) - 1))

    uf = UnionFind(len(paths))
    for d in range(threshold + 1):
        for i, j in buckets[d]:
            uf.union(i, j)

    members_by_root: Dict[int, List[int]] = defaultdict(list)
    for idx in range(len(paths)):
        members_by_root[uf.find(idx)].append(idx)

    # Surface biggest clusters first — they're usually the most interesting
    # to review (burst shots, screenshot loops).
    clusters_idx = [m for m in members_by_root.values() if len(m) > 1]
    clusters_idx.sort(key=lambda c: (-len(c), paths[c[0]]))
    clusters = [sorted(paths[i] for i in members) for members in clusters_idx]

    return jsonify({"clusters": clusters, "count": len(clusters)})


@app.route("/api/thumbnail")
def api_thumbnail():
    """Serve a JPEG thumbnail of one image inside the active input directory.

    The PIL+pillow-heif pipeline gives us .heic for free. Browser caching is
    fine — no cache-busting needed since the same path always produces the
    same thumbnail.
    """
    rel = request.args.get("path", "")
    try:
        px = max(32, min(1024, int(request.args.get("px", 320))))
    except ValueError:
        px = 320
    base_dir: Optional[Path] = STATE.get("input_dir")  # type: ignore[assignment]
    if base_dir is None:
        return jsonify({"error": "no active directory"}), 400
    full = _safe_resolve_in(base_dir, rel)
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
        output_directory : str  — absolute path; created if missing
        discards         : List[str] — rel paths (POSIX-style) to skip
        flatten          : bool — True drops the directory tree
    """
    data = request.get_json(silent=True) or {}
    raw_out = (data.get("output_directory") or "").strip()
    if not raw_out:
        return jsonify({"error": "output_directory is required"}), 400
    output_dir = Path(raw_out).expanduser().resolve()
    discards: Set[str] = set(data.get("discards") or [])
    flatten = bool(data.get("flatten"))
    base_dir: Optional[Path] = STATE.get("input_dir")  # type: ignore[assignment]
    if base_dir is None:
        return jsonify({"error": "scan a directory first"}), 400

    if output_dir == base_dir or base_dir in output_dir.parents:
        return jsonify({"error": "output directory cannot be inside the input directory"}), 400

    output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0
    errors: List[str] = []
    for src in base_dir.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(base_dir)
        if rel.as_posix() in discards:
            skipped += 1
            continue
        dest = output_dir / (rel.name if flatten else rel)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            copied += 1
        except Exception as e:
            errors.append(f"{rel}: {e}")

    return jsonify({
        "copied": copied,
        "skipped": skipped,
        "errors": errors[:10],
        "error_count": len(errors),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
