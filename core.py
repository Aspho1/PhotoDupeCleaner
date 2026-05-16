"""Shared photo-deduplication primitives.

Both the CLI ([main.py](main.py)) and the Flask web app ([app.py](app.py))
import from this module. Anything that touches images, hashing, or
clustering lives here; the two entry points are kept thin.

Conventions used throughout:
  - ``base_dir`` is the root directory the user is operating on.
  - File paths are tracked *relative* to ``base_dir`` so they survive
    being shipped to worker processes and back, and are stable as keys
    on the web side.
  - pHashes are stored as plain Python ``int`` so the Hamming-distance
    step can use ``(a ^ b).bit_count()`` — far cheaper than calling
    ``imagehash``'s subtraction operator millions of times.
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path
from typing import Any
import hashlib
import shutil
import warnings

import imagehash
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

# Teach PIL.Image.open to recognize .heic / .heif. Must run before any
# Image.open call; safe to call multiple times.
register_heif_opener()


ALLOWED_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


# ---------------------------------------------------------------------------
# Walking
# ---------------------------------------------------------------------------


def walk_images(
    base_dir: Path, excludes: list[str] | None = None
) -> tuple[list[Path], dict[str, dict[str, int]]]:
    """Recursively collect supported image paths under ``base_dir``.

    ``excludes`` is a list of substrings; any path whose string form
    contains one is skipped. Directories matching an exclude are pruned
    entirely (their image contents are counted into the report but not
    recursed into for image work).

    Returns ``(relative_paths, filtered)`` where ``filtered`` summarizes
    what was skipped — counts per excluded substring and counts per
    unsupported extension.
    """
    excludes = [e for e in (excludes or []) if e]
    filtered: dict[str, dict[str, int]] = {
        "extensions": {},
        "exclude_strs": {k: 0 for k in excludes},
    }
    results: list[Path] = []

    def _rec(dir_path: Path) -> None:
        if not dir_path.is_dir():
            raise ValueError(f"Path `{dir_path}` is not a directory.")
        for path in dir_path.glob("*"):
            if path.is_dir():
                matched = next((e for e in excludes if e in str(path)), None)
                if matched is not None:
                    # Count every image underneath, not just the directory.
                    for sub in path.rglob("*"):
                        if sub.is_file() and sub.suffix.lower() in ALLOWED_EXTS:
                            filtered["exclude_strs"][matched] += 1
                    continue
                _rec(path)
            else:
                ext = path.suffix.lower()
                if ext in ALLOWED_EXTS:
                    matched = next((e for e in excludes if e in str(path)), None)
                    if matched is not None:
                        filtered["exclude_strs"][matched] += 1
                    else:
                        results.append(path.relative_to(base_dir))
                else:
                    filtered["extensions"][ext] = filtered["extensions"].get(ext, 0) + 1

    _rec(base_dir)
    return results, filtered


def scan_extensions(base_dir: Path) -> dict[str, dict[str, int]]:
    """Walk ``base_dir`` once and report ``{ext: {count, bytes}}``.

    Used by the web /api/scan endpoint to give the user a preview of
    what's in the folder before they commit to the slow hashing step.
    """
    by_ext: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "bytes": 0})
    for p in base_dir.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower() or "(no ext)"
        by_ext[ext]["count"] += 1
        try:
            by_ext[ext]["bytes"] += p.stat().st_size
        except OSError:
            pass
    return {k: dict(v) for k, v in by_ext.items()}


# ---------------------------------------------------------------------------
# Method 0: byte-for-byte SHA-256
# ---------------------------------------------------------------------------


def sha256_duplicates(base_dir: Path, rel_paths: list[Path]) -> list[list[Path]]:
    """Find byte-for-byte duplicate files.

    Two-pass: bucket by file size first (cheap ``stat`` call, files of
    different sizes can't be identical), then SHA-256 only the buckets
    with collisions. Skips hashing the vast majority of unique files.
    """
    by_size: dict[int, list[Path]] = defaultdict(list)
    for v in rel_paths:
        size = (base_dir / v).stat().st_size
        by_size[size].append(v)

    dupes: list[list[Path]] = []
    for paths in by_size.values():
        if len(paths) < 2:
            continue
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for v in paths:
            with open(base_dir / v, "rb") as f:
                h = hashlib.file_digest(f, "sha256").hexdigest()
            by_hash[h].append(v)
        dupes.extend(group for group in by_hash.values() if len(group) > 1)
    return dupes


# ---------------------------------------------------------------------------
# Method 1: MSE on downsampled tensors
# ---------------------------------------------------------------------------

_MSE_WORKER_STATE: dict[str, Any] = {}


def _mse_init_worker(tensors: dict[int, np.ndarray], threshold: float) -> None:
    _MSE_WORKER_STATE["tensors"] = tensors
    _MSE_WORKER_STATE["threshold"] = threshold


def _mse_pair(pair: tuple[int, int]) -> tuple[int, int, float] | None:
    try:
        a, b = pair
        tensors = _MSE_WORKER_STATE["tensors"]
        threshold = _MSE_WORKER_STATE["threshold"]
        tA, tB = tensors[a], tensors[b]
        if tA.shape != tB.shape:
            return None
        mse = float(np.square(np.subtract(tA, tB)).mean())
        return (a, b, mse) if mse <= threshold else None
    except Exception:
        return None


def _load_tensor(args: tuple[Path, int, Path, int]) -> Any:
    """Worker: open one image, resize to ``px_size``, return as ndarray.

    On success: ``(num, tensor, original_shape, rel_path)``.
    On failure: ``{path_str: error_message}``.
    """
    base_dir, num, rel, px_size = args
    try:
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        img = Image.open(base_dir / rel)
        if img.getbands() != ("R", "G", "B"):
            img = img.convert("RGB")
        shape = np.asarray(img).shape
        img = img.resize((px_size, px_size), resample=Image.Resampling.BICUBIC)
        return (num, np.asarray(img), shape, rel)
    except Exception as e:
        return {str(rel): f"{e.__class__.__name__}: {e}"}


def compute_tensors(
    base_dir: Path, rel_paths: list[Path], px_size: int, processes: int
) -> tuple[dict[int, np.ndarray], dict[int, Path], dict[str, str]]:
    """Load every image as a ``px_size``×``px_size`` RGB tensor in parallel.

    Returns ``(tensors, filenames, invalid)`` keyed by an integer ID per
    image. The integer keys make the all-pairs MSE step in
    [mse_pairs](core.py) cheap to dispatch.
    """
    if not rel_paths:
        raise ValueError("No images to compare.")
    tensors: dict[int, np.ndarray] = {}
    filenames: dict[int, Path] = {}
    invalid: dict[str, str] = {}
    args = [(base_dir, i, rel_paths[i], px_size) for i in range(len(rel_paths))]
    with Pool(processes) as pool:
        for output in pool.imap_unordered(_load_tensor, args):
            if isinstance(output, dict):
                invalid.update(output)
            else:
                num, tensor, _shape, rel = output
                tensors[num] = tensor
                filenames[num] = rel
    return tensors, filenames, invalid


def mse_pairs(
    tensors: dict[int, np.ndarray], threshold: float, processes: int
) -> list[tuple[int, int, float]]:
    """All-pairs MSE: return every ``(i, j, mse)`` with ``mse <= threshold``.

    O(n²) in image count, but each pair is just an elementwise diff on
    tiny ``px_size`` tensors so the constant is small.
    """
    results: list[tuple[int, int, float]] = []
    with ProcessPoolExecutor(
        max_workers=processes,
        initializer=_mse_init_worker,
        initargs=(tensors, threshold),
    ) as ex:
        for result in ex.map(_mse_pair, combinations(tensors.keys(), 2), chunksize=64):
            if result is not None:
                results.append(result)
    return results


# ---------------------------------------------------------------------------
# Method 2: perceptual hash + Hamming distance
# ---------------------------------------------------------------------------


def _phash_one(args: tuple[Path, Path, int]) -> tuple[str, int | None]:
    """Worker: compute pHash for one image. Returns ``(rel_str, hash | None)``."""
    base_dir, rel, hash_size = args
    try:
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(base_dir / rel) as img:
            h = imagehash.phash(img, hash_size=hash_size)
        return (rel.as_posix(), int(str(h), 16))
    except Exception:
        return (rel.as_posix(), None)


def compute_phashes(
    base_dir: Path,
    rel_paths: list[Path],
    hash_size: int = 8,
    processes: int | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Compute pHashes for every supplied image, in parallel.

    Returns ``(hashes, failed)`` where ``hashes`` is keyed by POSIX-style
    relative path string (so it round-trips JSON cleanly for the web UI).
    """
    if not rel_paths:
        raise ValueError("No images to hash.")
    args = [(base_dir, rel, hash_size) for rel in rel_paths]
    hashes: dict[str, int] = {}
    failed: list[str] = []
    with ProcessPoolExecutor(max_workers=processes) as ex:
        for rel_str, h in ex.map(_phash_one, args, chunksize=16):
            if h is None:
                failed.append(rel_str)
            else:
                hashes[rel_str] = h
    return hashes, failed


# ---------------------------------------------------------------------------
# Clustering (used by Method 2)
# ---------------------------------------------------------------------------


class UnionFind:
    """Standard rank + path-compression union-find. ``n_components`` is O(n)."""

    def __init__(self, n: int) -> None:
        self.parent: list[int] = list(range(n))
        self.rank: list[int] = [0] * n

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


def build_distance_buckets(
    paths: list[str], hashes: dict[str, int], max_bits: int
) -> list[list[tuple[int, int]]]:
    """O(n²) one-time pass: bucket every pair by exact Hamming distance.

    ``buckets[d]`` is the list of ``(i, j)`` index pairs whose hashes
    differ in exactly ``d`` bits. Iterating ``buckets[0..threshold]``
    gives every pair we want to include at a given threshold — no
    recomputation per slider tick on the web side.
    """
    n = len(paths)
    hs = [hashes[p] for p in paths]
    buckets: list[list[tuple[int, int]]] = [[] for _ in range(max_bits + 1)]
    for i in range(n):
        hi = hs[i]
        for j in range(i + 1, n):
            d = (hi ^ hs[j]).bit_count()
            buckets[d].append((i, j))
    return buckets


def mst_max_edge(buckets: list[list[tuple[int, int]]], n: int) -> int:
    """Kruskal's MST trick: smallest threshold at which all ``n`` nodes merge.

    Beyond this threshold, raising the slider further can't change
    clusters — every image is already in one component. So this is the
    natural max for the threshold slider.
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


def cluster_at_threshold(
    paths: list[str],
    buckets: list[list[tuple[int, int]]],
    threshold: int,
) -> list[list[str]]:
    """Union-find over every pair within ``threshold`` bits; return clusters.

    Largest clusters first — usually the most interesting to review
    (burst shots, screenshot loops). Singleton components are dropped.
    """
    threshold = max(0, min(threshold, len(buckets) - 1))
    uf = UnionFind(len(paths))
    for d in range(threshold + 1):
        for i, j in buckets[d]:
            uf.union(i, j)

    members_by_root: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(paths)):
        members_by_root[uf.find(idx)].append(idx)

    clusters_idx = [m for m in members_by_root.values() if len(m) > 1]
    clusters_idx.sort(key=lambda c: (-len(c), paths[c[0]]))
    return [sorted(paths[i] for i in members) for members in clusters_idx]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def safe_resolve_in(base: Path, rel: str) -> Path | None:
    """Return ``base / rel`` resolved, but only if it lives inside ``base``.

    Guards against ``../`` path traversal — even on localhost we shouldn't
    serve arbitrary filesystem reads on demand from the thumbnail endpoint.
    """
    full = (base / rel).resolve()
    try:
        full.relative_to(base.resolve())
    except ValueError:
        return None
    return full


def copy_with_discards(
    base_dir: Path,
    output_dir: Path,
    discards: set[str],
    flatten: bool,
) -> dict[str, Any]:
    """Mirror ``base_dir`` into ``output_dir`` skipping any rel-path in ``discards``.

    ``discards`` are POSIX-style relative paths. Refuses to write into a
    location inside ``base_dir`` (would create copy-of-copy loops).
    Returns a summary dict suitable for JSON-ing back to the web client
    or printing from the CLI.
    """
    if output_dir == base_dir or base_dir in output_dir.parents:
        raise ValueError("output directory cannot be inside the input directory")

    output_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped = 0
    errors: list[str] = []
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

    return {
        "copied": copied,
        "skipped": skipped,
        "errors": errors[:10],
        "error_count": len(errors),
    }
