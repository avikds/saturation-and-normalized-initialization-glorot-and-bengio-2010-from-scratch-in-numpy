"""
dml_data.py
-----------
Minimal MNIST data loader for the saturation and normalized initialization project.

Usage
-----
    import dml_data
    ds = dml_data.load("mnist")

The returned object exposes:
    ds.x_train : uint8 array, shape (60000, 28, 28)
    ds.y_train : uint8 array, shape (60000,)
    ds.x_test  : uint8 array, shape (10000, 28, 28)
    ds.y_test  : uint8 array, shape (10000,)

MNIST files are downloaded from the public Google-hosted MNIST mirror
on first use and cached under the user's home directory.
"""

from __future__ import annotations

import gzip
import struct
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np


_BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _cache_directory() -> Path:
    """Return the local directory used to cache the compressed MNIST files."""
    return Path.home() / ".cache" / "dml_data" / "mnist"


def _download_file(filename: str, destination: Path) -> Path:
    """Download one MNIST archive if it is not already present."""
    if destination.is_file() and destination.stat().st_size > 0:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    url = _BASE_URL + filename
    temporary_path = destination.with_suffix(destination.suffix + ".part")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "dml-data-mnist-loader/1.0"},
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise RuntimeError(f"The downloaded file is empty: {filename}")

        temporary_path.replace(destination)

    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if temporary_path.exists():
            temporary_path.unlink()
        raise RuntimeError(
            f"Could not download MNIST file '{filename}'. "
            "Check your internet connection and try again."
        ) from exc

    return destination


def _read_images(path: Path) -> np.ndarray:
    """Read an IDX image archive and return images as a uint8 NumPy array."""
    try:
        with gzip.open(path, "rb") as file:
            header = file.read(16)
            if len(header) != 16:
                raise ValueError("The image archive has an incomplete header.")

            magic, count, rows, columns = struct.unpack(">IIII", header)

            if magic != 2051:
                raise ValueError(
                    f"Invalid MNIST image magic number: {magic}; expected 2051."
                )

            if rows != 28 or columns != 28:
                raise ValueError(
                    f"Unexpected MNIST image dimensions: {rows} x {columns}."
                )

            raw = file.read()

        expected_size = count * rows * columns
        if len(raw) != expected_size:
            raise ValueError(
                f"Image archive contains {len(raw)} data bytes; "
                f"expected {expected_size}."
            )

        return np.frombuffer(raw, dtype=np.uint8).reshape(
            count, rows, columns
        ).copy()

    except (OSError, EOFError) as exc:
        raise ValueError(f"Could not read MNIST image archive: {path}") from exc


def _read_labels(path: Path) -> np.ndarray:
    """Read an IDX label archive and return labels as a uint8 NumPy array."""
    try:
        with gzip.open(path, "rb") as file:
            header = file.read(8)
            if len(header) != 8:
                raise ValueError("The label archive has an incomplete header.")

            magic, count = struct.unpack(">II", header)

            if magic != 2049:
                raise ValueError(
                    f"Invalid MNIST label magic number: {magic}; expected 2049."
                )

            raw = file.read()

        if len(raw) != count:
            raise ValueError(
                f"Label archive contains {len(raw)} labels; expected {count}."
            )

        labels = np.frombuffer(raw, dtype=np.uint8).copy()

        if np.any(labels > 9):
            raise ValueError("MNIST contains a label outside the range 0-9.")

        return labels

    except (OSError, EOFError) as exc:
        raise ValueError(f"Could not read MNIST label archive: {path}") from exc


def load(name: str = "mnist") -> SimpleNamespace:
    """
    Load the MNIST dataset.

    Parameters
    ----------
    name : str, default="mnist"
        Dataset name. Only "mnist" is supported.

    Returns
    -------
    types.SimpleNamespace
        An object containing x_train, y_train, x_test, and y_test.
        Images are uint8 arrays with shape (N, 28, 28); labels are
        uint8 arrays with shape (N,).

    Notes
    -----
    The first call downloads the four compressed MNIST files.
    Subsequent calls reuse the local cache.
    """
    if not isinstance(name, str) or name.lower() != "mnist":
        raise ValueError(
            f"Unsupported dataset: {name!r}. This module supports only 'mnist'."
        )

    cache_dir = _cache_directory()
    paths = {}

    for key, filename in _FILES.items():
        paths[key] = _download_file(filename, cache_dir / filename)

    x_train = _read_images(paths["train_images"])
    y_train = _read_labels(paths["train_labels"])
    x_test = _read_images(paths["test_images"])
    y_test = _read_labels(paths["test_labels"])

    if len(x_train) != len(y_train):
        raise ValueError("MNIST training image and label counts do not match.")

    if len(x_test) != len(y_test):
        raise ValueError("MNIST test image and label counts do not match.")

    return SimpleNamespace(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
