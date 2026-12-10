"""Discover generated analysis QA images and persist their BIDS run ratings."""

from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from mne_bids import get_bids_path_from_fname
import yaml

from nih2mne.dataQA.analysis_images import QA_IMAGE_DESCRIPTIONS


QA_STATUSES = ("Neutral", "Good", "Bad")
QA_STATUS_FILENAME = "qa_status.yaml"


@dataclass(frozen=True)
class QAImage:
    path: Path
    key: tuple[str, str, str, str]


def iter_qa_images(qa_root, *, description=None, processing=None):
    """Find generated QA images under one project's QAfiles directory."""
    qa_root = Path(qa_root)
    descriptions = (description,) if description else QA_IMAGE_DESCRIPTIONS.values()
    markers = tuple(f"_desc-{value}_" for value in descriptions)
    for pattern in ("sub-*/meg/*_meg.png", "sub-*/ses-*/meg/*_meg.png"):
        for path in qa_root.glob(pattern):
            if not any(marker in path.name for marker in markers) or not path.is_file():
                continue
            try:
                bids = get_bids_path_from_fname(path, check=False)
            except ValueError:
                continue
            if (bids.description not in descriptions or not bids.subject or not bids.task
                    or bids.basename != path.name or bids.directory != path.parent):
                continue
            if processing is not None and bids.processing != processing:
                continue
            # Reuse BIDS's entity spelling and order for every distinguishing
            # label, including acquisition, recording, and processing variants.
            run_identity = bids.copy().update(
                subject=None, task=None, description=None, suffix=None, extension=None,
            ).basename
            if bids.run is None:
                run_identity = "_".join(filter(None, ("run-none", run_identity)))
            yield QAImage(path, (f"sub-{bids.subject}", f"task-{bids.task}",
                                 run_identity, bids.description))


def qa_projects(bids_root):
    """List derivative projects containing at least one generated QA image."""
    derivatives = Path(bids_root) / "derivatives"
    return sorted(path.parent.name for path in derivatives.glob("*/QAfiles")
                  if next(iter_qa_images(path), None) is not None)


def read_qa_status(path):
    """Load the rating log, reporting invalid content before any save."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
    except FileNotFoundError:
        return {}
    except (yaml.YAMLError, UnicodeError) as error:
        raise ValueError(f"Invalid QA ratings in {path}: {error}") from error
    if document is None:
        return {}

    def validate(tree, depth):
        if depth == 0:
            return tree in QA_STATUSES
        return isinstance(tree, dict) and all(
            isinstance(key, str) and validate(value, depth - 1)
            for key, value in tree.items()
        )

    if not validate(document, 4):
        raise ValueError(f"Invalid QA ratings structure in {path}")
    return document


def save_qa_status(path, key, status):
    """Merge one rating under a stable lock and replace the YAML atomically."""
    if status not in QA_STATUSES:
        raise ValueError(f"Invalid QA rating: {status}")
    subject, task, run, description = key
    path = Path(path).resolve()
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        document = read_qa_status(path)
        document.setdefault(subject, {}).setdefault(task, {}).setdefault(run, {})[
            description
        ] = status
        # Keep the temporary file on the same filesystem. The lock is on a
        # separate inode so it remains effective after replacing the YAML.
        with TemporaryDirectory(dir=path.parent) as scratch:
            output = Path(scratch) / path.name
            with output.open("w", encoding="utf-8") as stream:
                yaml.safe_dump(document, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            if path.exists():
                output.chmod(path.stat().st_mode & 0o777)
            output.replace(path)
