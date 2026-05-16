# DIRECTORY = Path('/home/argon/Pictures/phonePictures/DCIM')
# `uv run ./main.py -d "/home/argon/Pictures/phonePictures/DCIM" -o "/home/argon/Pictures/phonePicturesCleaned/"`
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings
from PIL import Image
from pathlib import Path
import argparse
import numpy as np
import imagehash
from multiprocessing import Pool
from pillow_heif import register_heif_opener

from validate import validateParam
from help import str_to_bool, str_to_int

# Teaches PIL.Image.open to recognize .heic / .heif files. Must run before
# any Image.open call; safe to call multiple times.
register_heif_opener()


THRESHOLD: float = 15.0
"""MSE threshold for method=1: pairs with mean-squared-error <= this are reported as near-duplicates."""

PHASH_THRESHOLD: int = 10
"""Hamming-distance threshold for method=2: pairs whose 64-bit pHashes differ in <= this many bits are reported."""





_WORKER_STATE = {}

def _init_worker(tensors, threshold):
    _WORKER_STATE["tensors"] = tensors
    _WORKER_STATE["threshold"] = threshold

def _find_matches(pair):
    try:
        a, b = pair
        tensors = _WORKER_STATE["tensors"]
        threshold = _WORKER_STATE["threshold"]
        tA, tB = tensors[a], tensors[b]
        if tA.shape != tB.shape:
            return None
        mse = np.square(np.subtract(tA, tB)).mean()
        return (a, b, float(mse)) if mse <= threshold else None
    except Exception as e:
        return ("ERROR", pair, repr(e))


class Build(object):
    """Walk a directory of photos and report duplicates using one of three strategies.

    method=0 — byte-for-byte hash equality (catches exact duplicates only)
    method=1 — MSE on downsampled tensors (catches near-duplicates, slower)
    method=2 — perceptual hash + Hamming distance (catches near-duplicates, fastest)
    """

    def __init__(
        self,
        directory: str,
        output_directory: str,
        preserve_structure: bool,
        exclude: List[str],
        processes: int,
        method: int,
        px_size: int,
    ) -> None:
        self.__directory: Path = validateParam._directory(directory)
        self.__output_directory: Path = validateParam._output_directory(output_directory)
        self.__preserve_structure: bool = validateParam._preserve_structure(preserve_structure)
        self.__exclude: List[str] = validateParam._exclude(exclude)
        self.__processes: int = validateParam._processes(processes)
        self.__method: int = validateParam._method(method)
        self.__px_size: int = validateParam._px_size(px_size)

        targets, filtered = self._get_targets()
        print(len(targets))
        print(filtered)

        if self.__method == 0:
            self._compare_by_hash(targets)
        elif self.__method == 1:
            tensor_dictionary, filename_dictionary, shape_dictionary, invalid_files = self._compute_tensors(targets)
            self._compare_by_MSE(tensor_dictionary, filename_dictionary, shape_dictionary)
        elif self.__method == 2:
            self._compare_by_phash(targets)


    def _get_targets(self) -> Tuple[np.ndarray, Dict[str, Dict[str, int]]]:
        """Walk the input directory and collect image paths.

        Returns:
            (targets, filtered) where ``targets`` is an ``np.ndarray`` of
            ``Path`` objects (relative to ``self.__directory``) for files
            matching ALLOWED_EXTS and not hitting any exclude string, and
            ``filtered`` summarizes what was skipped — counts per excluded
            string and counts per unmatched extension.
        """
        ALLOWED_EXTS = {'.png', ".jpeg", ".jpg", ".heic", ".heif"}
        excludes: List[str] = [e for e in self.__exclude if e]
        def _rec(dir_path: Path, all_paths: List[Path], filtered_extensions: Dict[str, Dict[str, int]]) -> None:
            if not dir_path.is_dir():
                raise ValueError(f"Path `{dir_path}` is not a directory. Cannot recurse. ")
            
            for path in dir_path.glob("*"):
            
                if path.is_dir():
                    matched = next((e for e in excludes if e in str(path)), None)
                    if matched is not None:
                        # Count every file underneath, not just the directory itself
                        for sub in path.rglob("*"):
                            if sub.is_file() and sub.suffix.lower() in ALLOWED_EXTS:
                                filtered_extensions['exclude_strs'][matched] += 1
                        continue
                    # Recurse on children
                    _rec(path, all_paths, filtered_extensions)
                else:
                    ext = path.suffix.lower()
                    # Filter files by extension 
                    if (path.suffix.lower() in ALLOWED_EXTS):
                        # Filter files by exclude arguments
                        matched = next((e for e in excludes if e in str(path)), None)
                        if matched is not None:
                            filtered_extensions['exclude_strs'][matched] += 1
                        else:
                            all_paths.append(path.relative_to(self.__directory))
                    else: 
                        filtered_extensions['extensions'][ext] = filtered_extensions['extensions'].get(ext, 0) + 1

        valid_files_list: List[Path] = []
        filtered: Dict[str,Dict[str,int]] = {'extensions': {}, 'exclude_strs': {k: 0 for k in excludes}}

        _rec(self.__directory, valid_files_list, filtered)

        return np.array(valid_files_list), filtered


    def _compute_tensors(
        self, targets: np.ndarray
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, Path], Dict[int, Any], Dict[str, str]]:
        """Load every target image as a downsampled ``np.ndarray`` in parallel.

        Images are resized to ``self.__px_size`` × ``self.__px_size`` inside
        ``_generate_tensor`` so the returned tensors are small and uniform
        — keeps the all-pairs MSE step in [_compare_by_MSE](main.py) cheap.

        Returns four dicts keyed by an integer ID per file:
            tensor_dictionary  — resized RGB tensor
            filename_dictionary — original (relative) Path
            shape_dictionary    — *original* image shape (before resize)
            invalid_files       — {path_string: error_message} for failures
        """
        tensor_dictionary: Dict[int, np.ndarray] = dict()
        filename_dictionary: Dict[int, Path] = dict()
        shape_dictionary: Dict[int, Any] = dict()
        invalid_files: Dict[str, str] = dict()

        if len(targets) <= 0:
            raise ValueError("No unfiltered files to compare.")
        with Pool(self.__processes) as pool:
            file_nums = [(i, targets[i]) for i in range(len(targets))]
            for output in pool.starmap(self._generate_tensor, file_nums):
                if isinstance(output, dict):
                    invalid_files.update(output)
                else:
                    filenum, tensor, shape, filepath = output
                    filename_dictionary[filenum] = filepath
                    shape_dictionary[filenum] = shape
                    tensor_dictionary[filenum] = tensor

        return tensor_dictionary, filename_dictionary, shape_dictionary, invalid_files


    def _generate_tensor(self, num: int, file: Path) -> Union[Dict[str, str], Tuple[int, np.ndarray, Tuple[int, ...], Path]]:
        """Load one image, convert to RGB, resize to ``self.__px_size``, return as a tensor.

        On success returns ``(num, resized_tensor, original_shape, file)``.
        On failure returns ``{path_string: error_message}`` so the caller
        can route it into ``invalid_files``.
        """
        try:
            # Handle warnings as exceptions
            warnings.simplefilter('error', UserWarning)
            warnings.simplefilter('error', Image.DecompressionBombWarning)

            img = Image.open(self.__directory / file)
            if img.getbands() != ('R', 'G', 'B'):
                img = img.convert('RGB')
            shape = np.asarray(img).shape
            img = img.resize((self.__px_size, self.__px_size), resample=Image.Resampling.BICUBIC)
            tensor = np.asarray(img)
            return (num, tensor, shape, file)
        except Exception as e:
            print(f"Error {e.__class__.__name__} loading image #{num} : '{file}' -> {e}")
            if e.__class__.__name__ == 'UnidentifiedImageError':
                return {str(Path(file)): 'UnidentifiedImageError: file could not be identified as image.'}
            else:
                return {str(Path(file)): str(e)}


    def _compare_by_hash(self, targets: np.ndarray) -> List[List[Path]]:
        """Find byte-for-byte duplicate files.

        Two-pass strategy: bucket by file size first (cheap ``stat`` call,
        files of different sizes can't be identical), then SHA-256 only the
        groups with collisions. Skips hashing for the vast majority of
        unique files.

        Returns a list of duplicate groups; each inner list is 2+ paths
        with identical contents.
        """
        import hashlib

        # Pass 1: bucket by file size
        by_size: Dict[int, List[Path]] = defaultdict(list)
        for v in targets:
            size = (self.__directory / v).stat().st_size
            by_size[size].append(v)

        # Pass 2: hash only within size-collisions
        dupes: List[List[Path]] = []
        for paths in by_size.values():
            if len(paths) < 2:
                continue

            by_hash: Dict[str, List[Path]] = defaultdict(list)
            for v in paths:
                with open(self.__directory / v, "rb") as f:
                    h = hashlib.file_digest(f, "sha256").hexdigest()
                by_hash[h].append(v)

            dupes.extend(group for group in by_hash.values() if len(group) > 1)
        print(dupes)
        return dupes

    
    def _compare_by_MSE(
        self,
        tensor_dictionary: Dict[int, np.ndarray],
        filename_dictionary: Dict[int, Path],
        shape_dictionary: Dict[int, Any],
    ) -> List[Tuple[int, int, float]]:
        """All-pairs MSE comparison on the downsampled tensors.

        Spawns a worker pool seeded once with the full tensor dict (via
        ``_init_worker``), then maps ``_find_matches`` over every unordered
        pair of IDs. Pairs with MSE <= ``THRESHOLD`` are reported.

        Cost is O(n²) in the number of images — the per-pair work is cheap
        because tensors are already downsampled to ``self.__px_size`` in
        [_generate_tensor](main.py).
        """
        results: List[Tuple[int, int, float]] = []
        with ProcessPoolExecutor(
            max_workers=self.__processes,
            initializer=_init_worker,
            initargs=(tensor_dictionary, THRESHOLD),
        ) as ex:
            for result in ex.map(_find_matches, combinations(tensor_dictionary.keys(), 2), chunksize=64):
                if result is None:
                    continue
                print(result)
                if result[0] == "ERROR":
                    continue
                results.append(result)  # type: ignore[arg-type]
        return results


    def _compare_by_phash(self, targets: np.ndarray) -> List[List[Path]]:
        """Find near-duplicates using perceptual hashing.

        Each image is reduced to a 64-bit pHash; two images are reported
        as near-duplicates when their hashes differ in <= ``PHASH_THRESHOLD``
        bits (Hamming distance). pHash is robust to small rotations, crops,
        and re-encodings — much more forgiving than byte-hash, and orders
        of magnitude faster than per-pair MSE since each comparison is one
        XOR + popcount on a 64-bit int.

        Returns a list of clusters; each cluster is a connected component
        of near-duplicate paths (transitive closure of the within-threshold
        pairs).
        """
        if len(targets) == 0:
            raise ValueError("No unfiltered files to compare.")

        # Phase 1 — compute pHash for every file (CPU-bound, parallelizable).
        file_nums = [(i, targets[i]) for i in range(len(targets))]
        hashes: Dict[int, int] = {}
        invalid: Dict[str, str] = {}
        with Pool(self.__processes) as pool:
            for output in pool.starmap(self._generate_phash, file_nums):
                if isinstance(output, dict):
                    invalid.update(output)
                else:
                    num, h, _path = output
                    hashes[num] = h

        if invalid:
            print(f"phash: {len(invalid)} file(s) failed to load")

        # Phase 2 — all-pairs Hamming distance. Fast: just XOR + bit_count.
        # For 64-bit ints this is a few ns per comparison.
        adjacency: Dict[int, List[int]] = defaultdict(list)
        for a, b in combinations(hashes.keys(), 2):
            distance = (hashes[a] ^ hashes[b]).bit_count()
            if distance <= PHASH_THRESHOLD:
                adjacency[a].append(b)
                adjacency[b].append(a)

        # Phase 3 — collapse near-duplicate edges into clusters via BFS.
        clusters: List[List[Path]] = []
        seen: set[int] = set()
        for node in hashes.keys():
            if node in seen or node not in adjacency:
                continue
            stack = [node]
            component: List[int] = []
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                component.append(cur)
                stack.extend(n for n in adjacency[cur] if n not in seen)
            if len(component) > 1:
                clusters.append([targets[i] for i in component])

        for cluster in clusters:
            print(cluster)
        return clusters


    def _generate_phash(self, num: int, file: Path) -> Union[Dict[str, str], Tuple[int, int, Path]]:
        """Compute a 64-bit perceptual hash for one image.

        Returns ``(num, hash_as_int, file)`` on success, or
        ``{path: error}`` on failure (same convention as ``_generate_tensor``).
        The hash is stored as a plain ``int`` so the Hamming distance step
        can use ``(a ^ b).bit_count()`` — far cheaper than calling the
        ``imagehash`` library's subtraction operator millions of times.
        """
        try:
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            img = Image.open(self.__directory / file)
            h = imagehash.phash(img)
            return (num, int(str(h), 16), file)
        except Exception as e:
            print(f"Error {e.__class__.__name__} hashing image #{num} : '{file}' -> {e}")
            return {str(Path(file)): str(e)}


if __name__ == "__main__":

    parser = argparse.ArgumentParser("uv run main.py")

    parser.add_argument('-d', '--directory', type=str,help='Path of the top directory to search.', required=True)
    # Make this optional eventually; should be able to delete in place once this is working correctly. 
    parser.add_argument('-o', '--output-directory', type=str, help='Path the output directory.', required=True)
    parser.add_argument('-e', '--exclude', type=str, nargs="+", help='One or more strings to exclude.', required=False, default = [''])
    parser.add_argument('-s', '--preserve-structure', type=lambda x: bool(str_to_bool(x)), help='Preserves hierarchy of input directory in the output directory (Flatten when false).', default=True)
    parser.add_argument('-p', '--processes', type=lambda x: int(str_to_int(x)), help='Number of processes to use. Default is 1.', required=False, default = 1)
    parser.add_argument(
        '-m', '--method',
        type=lambda x: int(str_to_int(x)),
        help=(
            'Comparison method. '
            '0: byte-for-byte SHA-256 (exact duplicates only). '
            '1: MSE on downsampled tensors (near-duplicates, slower). '
            '2: perceptual hash + Hamming distance (near-duplicates, fastest).'
        ),
        required=False, default=0,
    )
    parser.add_argument(
        '-x', '--px-size',
        type=lambda x: int(str_to_int(x)),
        help='Edge length in pixels for the downscaled square used by method=1. Lower is faster but loses detail; try powers of 2 (32, 64, 128).',
        required=False, default=64,
    )


    args = parser.parse_args()

    if not os.path.exists(args.output_directory):
        os.makedirs(args.output_directory)    

    build = Build(
        directory=args.directory,
        output_directory=args.output_directory,
        preserve_structure=args.preserve_structure,
        exclude=args.exclude,
        processes=args.processes,
        method=args.method,
        px_size=args.px_size
    )




