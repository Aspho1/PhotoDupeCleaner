"""Tests for [core.py](../core.py).

The synthetic ``image_tree`` fixture (see [conftest.py](conftest.py)) lays
out one cluster of four equivalent images (a, a_copy, b, sub/a_sub), one
unrelated singleton (c), and some non-image / excluded content. Most
assertions are expressed in terms of that known structure.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import core

# ---------------------------------------------------------------------------
# Walking
# ---------------------------------------------------------------------------


def test_walk_images_finds_all_supported(image_tree: Path) -> None:
    rels, filtered = core.walk_images(image_tree)
    names = sorted(p.as_posix() for p in rels)
    assert names == [
        "a.png",
        "a_copy.png",
        "b.png",
        "c.png",
        "junk/thumb.png",
        "sub/a_sub.png",
    ]
    # ".txt" doesn't match ALLOWED_EXTS, so it goes into the filtered report.
    assert filtered["extensions"][".txt"] == 1


def test_walk_images_excludes_substring(image_tree: Path) -> None:
    rels, filtered = core.walk_images(image_tree, excludes=["junk"])
    names = {p.as_posix() for p in rels}
    assert "junk/thumb.png" not in names
    # The exclude reporter counts the image hiding under the pruned dir.
    assert filtered["exclude_strs"]["junk"] == 1


def test_walk_images_empty_excludes(image_tree: Path) -> None:
    # Empty strings should be dropped, not treated as "match everything".
    rels, _ = core.walk_images(image_tree, excludes=["", None])  # type: ignore[list-item]
    assert len(rels) == 6


def test_scan_extensions_reports_counts_and_bytes(image_tree: Path) -> None:
    report = core.scan_extensions(image_tree)
    assert report[".png"]["count"] == 6
    assert report[".png"]["bytes"] > 0
    assert report[".txt"]["count"] == 1


# ---------------------------------------------------------------------------
# UnionFind
# ---------------------------------------------------------------------------


def test_unionfind_basic() -> None:
    uf = core.UnionFind(5)
    assert uf.find(0) == 0
    assert uf.union(0, 1) is True
    assert uf.union(1, 0) is False  # already merged
    uf.union(2, 3)
    uf.union(3, 4)
    # Two components: {0,1} and {2,3,4}
    roots = {uf.find(i) for i in range(5)}
    assert len(roots) == 2
    # Cross-merge collapses everything.
    uf.union(0, 4)
    assert len({uf.find(i) for i in range(5)}) == 1


# ---------------------------------------------------------------------------
# Method 0: SHA-256
# ---------------------------------------------------------------------------


def test_sha256_duplicates_finds_exact_copies(image_tree: Path) -> None:
    rels, _ = core.walk_images(image_tree)
    groups = core.sha256_duplicates(image_tree, rels)
    assert len(groups) == 1
    paths = sorted(p.as_posix() for p in groups[0])
    # b.png was nudged, so it must NOT be in the exact-duplicate group.
    assert paths == ["a.png", "a_copy.png", "sub/a_sub.png"]


def test_sha256_duplicates_with_no_duplicates(tmp_path: Path) -> None:
    # Single image → no group.
    import numpy as np
    from PIL import Image

    Image.fromarray(np.zeros((10, 10, 3), dtype="uint8")).save(tmp_path / "x.png")
    rels, _ = core.walk_images(tmp_path)
    assert core.sha256_duplicates(tmp_path, rels) == []


# ---------------------------------------------------------------------------
# Method 1: MSE
# ---------------------------------------------------------------------------


def test_mse_pipeline_clusters_near_dupes(image_tree: Path) -> None:
    rels, _ = core.walk_images(image_tree)
    tensors, filenames, invalid = core.compute_tensors(image_tree, rels, px_size=32, processes=1)
    assert not invalid
    assert len(tensors) == len(rels)

    pairs = core.mse_pairs(tensors, threshold=15.0, processes=1)
    # Every pair we get back must be within threshold.
    assert all(mse <= 15.0 for _, _, mse in pairs)

    # The 4-image cluster (a, a_copy, b, a_sub) yields C(4,2)=6 pairs.
    # Anything involving c or junk/thumb.png is unrelated noise, well above
    # threshold.
    name_for_id = {fid: filenames[fid].as_posix() for fid in tensors}
    in_cluster = {"a.png", "a_copy.png", "b.png", "sub/a_sub.png"}
    cluster_pair_count = sum(
        1 for a, b, _ in pairs if name_for_id[a] in in_cluster and name_for_id[b] in in_cluster
    )
    assert cluster_pair_count == 6


def test_compute_tensors_raises_on_empty() -> None:
    with pytest.raises(ValueError):
        core.compute_tensors(Path("/tmp"), [], px_size=16, processes=1)


# ---------------------------------------------------------------------------
# Method 2: pHash + clustering
# ---------------------------------------------------------------------------


def test_phash_pipeline_clusters_near_dupes(image_tree: Path) -> None:
    rels, _ = core.walk_images(image_tree)
    hashes, failed = core.compute_phashes(image_tree, rels, hash_size=8, processes=1)
    assert not failed
    assert len(hashes) == 6

    paths = sorted(hashes.keys())
    buckets = core.build_distance_buckets(paths, hashes, max_bits=64)
    # Sanity: total pair count adds up to C(n, 2).
    n = len(paths)
    assert sum(len(bucket) for bucket in buckets) == n * (n - 1) // 2

    # At T=0 we should still cluster the byte-identical files. b.png is a
    # near-dupe so it might join only at a slightly higher threshold; the
    # exact-identical copies definitely do at T=0.
    exact_clusters = core.cluster_at_threshold(paths, buckets, threshold=0)
    flat = {p for cluster in exact_clusters for p in cluster}
    assert {"a.png", "a_copy.png", "sub/a_sub.png"} <= flat

    # At a generous threshold the near-dupe also joins the main cluster.
    relaxed = core.cluster_at_threshold(paths, buckets, threshold=10)
    main = max(relaxed, key=len)
    assert {"a.png", "a_copy.png", "b.png", "sub/a_sub.png"} <= set(main)


def test_cluster_at_threshold_singletons_dropped(image_tree: Path) -> None:
    rels, _ = core.walk_images(image_tree)
    hashes, _ = core.compute_phashes(image_tree, rels, hash_size=8, processes=1)
    paths = sorted(hashes.keys())
    buckets = core.build_distance_buckets(paths, hashes, max_bits=64)
    clusters = core.cluster_at_threshold(paths, buckets, threshold=0)
    # No 1-element clusters in the output.
    assert all(len(cluster) >= 2 for cluster in clusters)


def test_cluster_at_threshold_clamps_high_threshold(image_tree: Path) -> None:
    rels, _ = core.walk_images(image_tree)
    hashes, _ = core.compute_phashes(image_tree, rels, hash_size=8, processes=1)
    paths = sorted(hashes.keys())
    buckets = core.build_distance_buckets(paths, hashes, max_bits=64)
    # Anything past max_bits should clamp, not crash.
    huge = core.cluster_at_threshold(paths, buckets, threshold=10_000)
    saturated = core.cluster_at_threshold(paths, buckets, threshold=64)
    assert huge == saturated


def test_mst_max_edge_finds_merge_threshold() -> None:
    # 3 nodes; pair (0,1) at d=2, (1,2) at d=5, (0,2) at d=7.
    # MST merges everyone after we include d <= 5.
    paths = ["x", "y", "z"]
    hashes = {"x": 0b0000, "y": 0b0011, "z": 0b1110}
    buckets = core.build_distance_buckets(paths, hashes, max_bits=4)
    assert core.mst_max_edge(buckets, n=3) == 3  # d(y,z) = 0011 XOR 1110 = 1101 → 3 bits


def test_mst_max_edge_singleton() -> None:
    assert core.mst_max_edge([], n=1) == 0


# ---------------------------------------------------------------------------
# Path safety + copy
# ---------------------------------------------------------------------------


def test_safe_resolve_in_blocks_traversal(image_tree: Path) -> None:
    assert core.safe_resolve_in(image_tree, "a.png") == image_tree.resolve() / "a.png"
    assert core.safe_resolve_in(image_tree, "../etc/passwd") is None
    # Symlink-style absolute escape attempt: result is outside base → None
    assert core.safe_resolve_in(image_tree, "/etc/passwd") is None


def test_copy_with_discards_preserves_structure(image_tree: Path, output_dir: Path) -> None:
    summary = core.copy_with_discards(
        image_tree, output_dir, discards={"a_copy.png", "sub/a_sub.png"}, flatten=False
    )
    assert summary["copied"] == 5  # 7 total files − 2 discarded
    assert summary["skipped"] == 2
    assert summary["error_count"] == 0
    assert (output_dir / "a.png").is_file()
    assert (output_dir / "sub" / "a_sub.png").is_file() is False
    assert (output_dir / "junk" / "thumb.png").is_file()


def test_copy_with_discards_flatten(image_tree: Path, output_dir: Path) -> None:
    core.copy_with_discards(image_tree, output_dir, discards=set(), flatten=True)
    # Flattened: no subdirectories remain in the output.
    assert not (output_dir / "sub").exists()
    # The nested image lands at the top level under its bare name.
    assert (output_dir / "a_sub.png").is_file()


def test_copy_with_discards_refuses_nested_output(image_tree: Path) -> None:
    nested = image_tree / "inside"
    with pytest.raises(ValueError, match="inside the input"):
        core.copy_with_discards(image_tree, nested, discards=set(), flatten=False)
