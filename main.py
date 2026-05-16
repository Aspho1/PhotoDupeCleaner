"""PhotoDupeCleaner CLI.

Walks a directory, finds duplicate or near-duplicate images, and (if
``--output-directory`` is given) writes a deduplicated copy of the tree
to that location.

Example:
    uv run ./main.py -d ~/Pictures/in -o ~/Pictures/out -m 2

All the heavy lifting lives in [core.py](core.py) so the web app and
the CLI share one implementation.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import os

import core

# Defaults that used to live as module constants in the old main.py.
DEFAULT_MSE_THRESHOLD: float = 15.0
DEFAULT_PHASH_THRESHOLD: int = 10


def _str_to_bool(v: str) -> bool:
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected")


def _existing_dir(value: str) -> Path:
    p = Path(value).expanduser()
    if not p.is_dir():
        raise argparse.ArgumentTypeError(f'Directory "{p}" does not exist')
    return p


def _processes(value: str) -> int:
    n = int(value)
    cap = os.cpu_count() or 1
    if n == 0 or n < -1 or n > cap:
        raise argparse.ArgumentTypeError(f"processes must be -1 or in 1..{cap} (got {n})")
    return n


def _positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be > 0 (try a power of 2: 16, 32, 64, 128)")
    return n


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("uv run main.py")
    p.add_argument(
        "-d",
        "--directory",
        type=_existing_dir,
        required=True,
        help="Path of the top directory to search.",
    )
    p.add_argument(
        "-o",
        "--output-directory",
        type=str,
        required=False,
        default=None,
        help="If given, deduplicated copy is written here. Created if missing.",
    )
    p.add_argument(
        "-e",
        "--exclude",
        type=str,
        nargs="+",
        default=[],
        help="One or more substrings; paths containing any are skipped.",
    )
    p.add_argument(
        "-s",
        "--preserve-structure",
        type=_str_to_bool,
        default=True,
        help="Preserve input dir hierarchy in the output (flatten when false).",
    )
    p.add_argument(
        "-p",
        "--processes",
        type=_processes,
        default=1,
        help="Number of worker processes. -1 = all cores. Default 1.",
    )
    p.add_argument(
        "-m",
        "--method",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help=(
            "Comparison method. "
            "0: byte-for-byte SHA-256 (exact duplicates only). "
            "1: MSE on downsampled tensors (near-duplicates, slower). "
            "2: perceptual hash + Hamming distance (near-duplicates, fastest)."
        ),
    )
    p.add_argument(
        "-x",
        "--px-size",
        type=_positive_int,
        default=64,
        help="Edge length in pixels for the downscaled square used by method=1.",
    )
    p.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=None,
        help=(
            "Distance threshold. method=1: MSE cutoff (float, default 15.0). "
            "method=2: Hamming-distance cutoff in bits (int, default 10)."
        ),
    )
    return p


def _resolve_processes(n: int) -> int:
    return os.cpu_count() or 1 if n == -1 else n


def _find_duplicate_groups(
    base_dir: Path,
    rel_paths: list[Path],
    method: int,
    processes: int,
    px_size: int,
    threshold: float | None,
) -> list[list[Path]]:
    """Dispatch to the requested method, normalize output as groups of rel paths.

    A "group" is a set of files considered equivalent — the first member
    is the one we keep, the rest are discarded.
    """
    if method == 0:
        return core.sha256_duplicates(base_dir, rel_paths)

    if method == 1:
        mse_cutoff = DEFAULT_MSE_THRESHOLD if threshold is None else float(threshold)
        tensors, filenames, invalid = core.compute_tensors(
            base_dir,
            rel_paths,
            px_size=px_size,
            processes=processes,
        )
        if invalid:
            print(f"method=1: {len(invalid)} file(s) failed to load")
        pairs = core.mse_pairs(tensors, threshold=mse_cutoff, processes=processes)
        # Collapse pairwise matches into connected components.
        ids = list(tensors.keys())
        index = {fid: i for i, fid in enumerate(ids)}
        uf = core.UnionFind(len(ids))
        for a, b, _mse in pairs:
            uf.union(index[a], index[b])
        groups: dict[int, list[Path]] = {}
        for fid in ids:
            root = uf.find(index[fid])
            groups.setdefault(root, []).append(filenames[fid])
        return [g for g in groups.values() if len(g) > 1]

    # method == 2
    bit_cutoff = DEFAULT_PHASH_THRESHOLD if threshold is None else int(threshold)
    hashes, failed = core.compute_phashes(base_dir, rel_paths, processes=processes)
    if failed:
        print(f"method=2: {len(failed)} file(s) failed to hash")
    paths = sorted(hashes.keys())
    max_bits = 8 * 8  # default hash_size=8 in core.compute_phashes
    buckets = core.build_distance_buckets(paths, hashes, max_bits)
    clusters_str = core.cluster_at_threshold(paths, buckets, bit_cutoff)
    return [[Path(p) for p in cluster] for cluster in clusters_str]


def main() -> None:
    args = _build_parser().parse_args()
    base_dir: Path = args.directory
    processes = _resolve_processes(args.processes)

    rel_paths, filtered = core.walk_images(base_dir, excludes=args.exclude)
    print(f"Found {len(rel_paths)} image(s).")
    if any(filtered["exclude_strs"].values()) or filtered["extensions"]:
        print(f"Filtered: {filtered}")
    if not rel_paths:
        return

    groups = _find_duplicate_groups(
        base_dir,
        rel_paths,
        method=args.method,
        processes=processes,
        px_size=args.px_size,
        threshold=args.threshold,
    )

    print(f"Found {len(groups)} duplicate group(s):")
    for g in groups:
        print(f"  keep: {g[0]}")
        for extra in g[1:]:
            print(f"  drop: {extra}")

    if args.output_directory is None:
        return

    # Keep group[0] in each cluster, discard the rest. Group ordering is
    # method-dependent but stable within a run.
    discards: set[str] = {p.as_posix() for g in groups for p in g[1:]}
    output_dir = Path(args.output_directory).expanduser().resolve()
    try:
        summary = core.copy_with_discards(
            base_dir,
            output_dir,
            discards,
            flatten=not args.preserve_structure,
        )
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    print(
        f"copied={summary['copied']} skipped={summary['skipped']} "
        f"errors={summary['error_count']}"
    )
    for err in summary["errors"]:
        print(f"  {err}")


if __name__ == "__main__":
    main()
