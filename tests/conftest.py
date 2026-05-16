"""Shared pytest fixtures.

The ``image_tree`` fixture lays out a small synthetic directory with a
known duplicate / near-duplicate structure so every test can reuse the
same expectations:

    tree/
      a.png            base image
      a_copy.png       byte-identical copy of a
      b.png            visually near-identical to a (a few pixels nudged)
      c.png            unrelated random noise
      sub/
        a_sub.png      byte-identical copy of a (nested)
      junk/
        notes.txt      non-image, should be reported under filtered.extensions
        thumb.png      lives under a path containing "junk" — used for exclude tests

So under the default rules: 4 files form one cluster (a, a_copy, b, a_sub),
c is a singleton, notes.txt is filtered by extension, thumb.png is filtered
when the caller passes ``excludes=["junk"]``.
"""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest
from PIL import Image


@pytest.fixture()
def image_tree(tmp_path: Path) -> Path:
    """Build a deterministic image tree in a tmp dir; return the root."""
    rng = np.random.default_rng(seed=42)

    a = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    b = a.copy()
    # Nudge a small block — too small to perturb pHash but enough to make
    # the SHA differ. Keeps b in the same cluster under MSE and pHash but
    # NOT a byte-for-byte duplicate.
    b[0:2, 0:2] = (b[0:2, 0:2].astype(int) + 1) % 256
    c = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    # thumb is its own unrelated draw — kept distinct from c so it doesn't
    # accidentally form a second duplicate group with c.png.
    thumb = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)

    root = tmp_path / "tree"
    (root / "sub").mkdir(parents=True)
    (root / "junk").mkdir()

    Image.fromarray(a).save(root / "a.png")
    Image.fromarray(a).save(root / "a_copy.png")
    Image.fromarray(b).save(root / "b.png")
    Image.fromarray(c).save(root / "c.png")
    Image.fromarray(a).save(root / "sub" / "a_sub.png")

    # Non-image and an excluded-path image
    (root / "junk" / "notes.txt").write_text("not an image")
    Image.fromarray(thumb).save(root / "junk" / "thumb.png")

    return root


@pytest.fixture()
def output_dir(tmp_path: Path) -> Path:
    """Empty output directory that lives outside ``image_tree``'s root.

    ``copy_with_discards`` refuses to write into the input tree, so we
    need a separate sibling location.
    """
    out = tmp_path / "out"
    if out.exists():
        shutil.rmtree(out)
    return out
