"""Generate cortical parcel locations in MEG device coordinates and view them.

Use `python -m nih2mne.utilities.all_roi_plotter generate --help` to see the
recording and anatomy options. Run the `view` subcommand on the same BIDS root
to compare the saved locations without loading the original recordings.
"""

from __future__ import annotations

import argparse
from functools import cached_property
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mne
from mne.coreg import fit_matched_points
from mne.transforms import Transform, apply_trans, combine_transforms, invert_transform
from mne_bids import BIDSPath, find_matching_paths, get_bids_path_from_fname, read_raw_bids
from mne_bids.config import ALLOWED_DATATYPE_EXTENSIONS, BIDS_VERSION
import nibabel as nib
import numpy as np
import yaml


_LOGGER = logging.getLogger(__name__)
_VERSION = "1.0"
_SCHEMA_VERSION = 1
_ATLAS = "aparc_sub"
_HEMISPHERES = ("lh", "rh")
_OUTPUT_SUFFIX = "parcel_centroid_loc"
_TRANSFORM_ENTITIES = ("subject", "session", "task", "acquisition", "run", "recording")
_EMPTYROOM_TASKS = {"empty", "emptyroom", "noise"}
_DEVICE_FRAME = Transform("meg", "head")["from"]
_HEAD_FRAME = Transform("meg", "head")["to"]
_MRI_FRAME = Transform("head", "mri")["to"]
_HELMET_TOLERANCE_M = 0.0005
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _sim_root(bids_root):
    return bids_root / "derivatives" / "SIM"


def _bids_label(value, prefix):
    label = value.removeprefix(prefix)
    if not label or not label.isascii() or not label.isalnum():
        raise ValueError(f"Invalid BIDS label {value!r}")
    return label


def _display_path(path, root):
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def _discover_recordings(root, subject, session=None, task=None, run=None):
    if subject.casefold() == "emptyroom":
        raise ValueError("Select a participant instead of the empty-room subject")
    matches = find_matching_paths(
        root, subjects=subject, sessions=session, tasks=task, datatypes=["meg"],
        suffixes=["meg"], extensions=ALLOWED_DATATYPE_EXTENSIONS["meg"],
    )
    grouped = {}
    for match in matches:
        if not match.fpath.is_relative_to(root / f"sub-{subject}") or not match.task:
            continue
        if match.task.casefold() in _EMPTYROOM_TASKS:
            continue
        if run is not None and (match.run is None or int(match.run) != run):
            continue
        output = _output_path(match)
        grouped.setdefault(output, []).append(match)

    recordings = []
    invalid = []
    for output, group in sorted(grouped.items()):
        if len(group) == 1 and group[0].split is None:
            recordings.append(group[0])
            continue
        first_parts = [
            item for item in group if item.split is not None and int(item.split) == 1
        ]
        if (
            len(first_parts) != 1
            or any(item.extension != ".fif" or item.split is None for item in group)
        ):
            invalid.append(f"Ambiguous MEG files or missing first split for {output.name}")
        else:
            recordings.append(first_parts[0])
    if not grouped:
        raise FileNotFoundError(f"No matching participant MEG recordings in sub-{subject}")
    return recordings, invalid


def _output_path(recording):
    path = recording.copy().update(
        root=_sim_root(Path(recording.root)), split=None,
        suffix=_OUTPUT_SUFFIX, extension=".yml", check=False,
    )
    return path.directory / path.basename


def _find_preprocessing_transform(recording):
    root = Path(recording.root) / "derivatives" / "preprocessing"
    if not root.is_dir():
        return None
    candidates = find_matching_paths(
        root, subjects=recording.subject, sessions=recording.session,
        tasks=recording.task, datatypes=["meg"], suffixes=["trans"], extensions=[".fif"],
    )
    exact = [
        candidate.fpath for candidate in candidates
        if all(getattr(candidate, key) == getattr(recording, key) for key in _TRANSFORM_ENTITIES)
        and candidate.split is None
        and candidate.processing is None
        and candidate.description is None
        and candidate.space is None
    ]
    if len(exact) > 1:
        raise ValueError(f"Multiple matching preprocessing transforms: {exact}")
    return exact[0] if exact else None


def _as_rigid_transform(transform, source, destination, name):
    """Return a finite, proper rigid transform in the requested direction."""
    if transform is None or {transform["from"], transform["to"]} != {source, destination}:
        raise ValueError(f"{name} has a missing or unexpected coordinate frame")
    matrix = np.asarray(transform["trans"], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 4 by 4 matrix")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
    ):
        raise ValueError(f"{name} must represent a rigid rotation and translation")
    return transform if transform["from"] == source else invert_transform(transform)


def _sidecar_for_image(image):
    if image.name.endswith(".nii.gz"):
        return image.with_name(image.name.removesuffix(".nii.gz") + ".json")
    if image.suffix == ".nii":
        return image.with_suffix(".json")
    raise ValueError(f"Expected a T1w NIfTI file, got {image}")


def _select_mri(root, subject, mri_json=None, t1w=None):
    if mri_json is not None:
        if mri_json.suffix != ".json":
            raise ValueError(f"Expected a T1w JSON sidecar, got {mri_json}")
        images = [
            mri_json.with_suffix(ext) for ext in (".nii", ".nii.gz")
            if mri_json.with_suffix(ext).is_file()
        ]
        if len(images) != 1:
            raise ValueError(f"Expected one companion .nii or .nii.gz file for {mri_json}")
        t1w = images[0]
    if t1w is None:
        qa_path = root / "derivatives" / "megQA" / f"sub-{subject}.yml"
        if qa_path.is_file():
            from nih2mne.dataQA.bids_project_interface import load_megqa_file

            selected = load_megqa_file(subject, root).mri
            if selected not in (None, "Multiple"):
                t1w = Path(selected).expanduser()
                if not t1w.is_absolute():
                    t1w = root / t1w
        if t1w is None:
            images = [
                match.fpath for match in find_matching_paths(
                    root, subjects=subject, datatypes=["anat"], suffixes=["T1w"],
                    extensions=[".nii", ".nii.gz"],
                )
                if match.fpath.is_relative_to(root / f"sub-{subject}")
            ]
            if len(images) != 1:
                raise ValueError(
                    f"Expected one selected T1w MRI for sub-{subject}, found {len(images)}. "
                    "Supply --mri-json or --t1w."
                )
            t1w = images[0]
    image_sidecar = _sidecar_for_image(t1w)
    path_info = get_bids_path_from_fname(t1w, check=False)
    if path_info.subject != subject or path_info.suffix != "T1w":
        raise ValueError(f"Expected a BIDS T1w image for sub-{subject}, got {t1w}")
    if not t1w.is_file() or not image_sidecar.is_file():
        raise FileNotFoundError(f"Expected both T1w image and landmark sidecar: {t1w}, {image_sidecar}")
    return t1w, image_sidecar


def _fiducials(values, source):
    error_message = f"{source} must give three finite coordinates for each of NAS, LPA, and RPA"
    try:
        points = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError(error_message) from error
    if points.shape != (3, 3) or points.dtype.kind not in "fiu" or not np.isfinite(points).all():
        raise ValueError(error_message)
    if np.linalg.matrix_rank(points[1:] - points[0]) != 2:
        raise ValueError(f"NAS, LPA, and RPA in {source} must be distinct and noncollinear")
    return points


def _mri_fiducials(t1w, sidecar, freesurfer_t1):
    metadata = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    landmarks = metadata.get("AnatomicalLandmarkCoordinates", {}) if isinstance(metadata, dict) else {}
    if not isinstance(landmarks, dict):
        raise ValueError(f"Invalid AnatomicalLandmarkCoordinates in {sidecar}")
    landmarks = {name.upper(): value for name, value in landmarks.items()}
    voxels = _fiducials(
        [landmarks.get("NAS", landmarks.get("NASION")), landmarks.get("LPA"), landmarks.get("RPA")],
        sidecar,
    )
    t1_header = nib.load(freesurfer_t1).header
    vox_to_surface_ras = (
        t1_header.get_vox2ras_tkr() @ t1_header.get_ras2vox() @ nib.load(t1w).affine
    )
    return apply_trans(vox_to_surface_ras, voxels) * 1e-3


def _head_mri_transform(recording, raw, anatomy, trans_path=None, mri_json=None, t1w=None):
    root = Path(recording.root)
    trans_path = trans_path if trans_path is not None else _find_preprocessing_transform(recording)
    if trans_path is not None:
        try:
            transform = mne.read_trans(trans_path)
        except (OSError, ValueError, RuntimeError, AttributeError) as error:
            raise ValueError(f"Could not read head–MRI transform {trans_path}: {error}") from error
        source = {"method": "fif", "path": _display_path(trans_path, root)}
    else:
        image, sidecar = _select_mri(root, recording.subject, mri_json, t1w)
        mri_points = _mri_fiducials(image, sidecar, anatomy.subject_dir / "mri" / "T1.mgz")
        montage = raw.get_montage()
        positions = montage.get_positions() if montage is not None else {}
        if positions.get("coord_frame") != "head":
            raise ValueError("The MEG recording must provide head-frame digitized NAS, LPA, and RPA")
        head_points = _fiducials(
            [positions.get("nasion"), positions.get("lpa"), positions.get("rpa")], recording.basename,
        )
        transform = Transform("head", "mri", fit_matched_points(head_points, mri_points, scale=False))
        source = {
            "method": "landmarks",
            "mri_json": _display_path(sidecar, root),
            "t1w": _display_path(image, root),
        }
    name = f"Head–MRI transform from {source.get('path', source.get('mri_json'))}"
    transform = _as_rigid_transform(transform, _HEAD_FRAME, _MRI_FRAME, name)
    return transform, {**source, "head_to_mri": transform["trans"].tolist()}


def _surface_geometry(path):
    """Return white-surface vertices in meters, vertex areas and outward normals."""
    vertices, triangles = mne.read_surface(path)
    edges_1 = vertices[triangles[:, 1]] - vertices[triangles[:, 0]]
    edges_2 = vertices[triangles[:, 2]] - vertices[triangles[:, 0]]
    face_normals = np.cross(edges_1, edges_2)
    face_area_share = np.linalg.norm(face_normals, axis=1) / 6
    vertex_areas = np.zeros(len(vertices))
    normals = np.zeros_like(vertices, dtype=float)
    for corner in triangles.T:
        np.add.at(vertex_areas, corner, face_area_share)
        np.add.at(normals, corner, face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    np.divide(normals, lengths, where=lengths > 0, out=normals)
    return vertices * 1e-3, vertex_areas, normals


class _Anatomy:
    """Load the atlas once and defer the subject morph until an output needs it."""

    def __init__(self, subject_dir, fsaverage):
        self.subject_dir = subject_dir
        self.fsaverage = fsaverage
        inputs = {}
        for hemi in _HEMISPHERES:
            inputs[f"atlas/{hemi}.annot"] = fsaverage / "label" / f"{hemi}.{_ATLAS}.annot"
            for surface in ("white", "sphere.reg"):
                inputs[f"fsaverage/{hemi}.{surface}"] = fsaverage / "surf" / f"{hemi}.{surface}"
                inputs[f"subject/{hemi}.{surface}"] = subject_dir / "surf" / f"{hemi}.{surface}"
        self.fingerprints = {}
        for name, path in inputs.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing FreeSurfer or {_ATLAS} atlas input: {path}")
            with path.open("rb") as stream:
                self.fingerprints[name] = sha256(stream.read()).hexdigest()

    @cached_property
    def labels(self):
        # MNE takes a FreeSurfer subject name. A staging tree also keeps MNE's
        # morph-map cache out of the original FreeSurfer directories.
        with TemporaryDirectory(prefix="nih2mne-roi-atlas-") as directory:
            Path(directory, "fsaverage").symlink_to(self.fsaverage, target_is_directory=True)
            return [
                label for label in mne.read_labels_from_annot(
                    "fsaverage", parc=_ATLAS, subjects_dir=directory,
                )
                if label.name not in {"unknown-lh", "unknown-rh"}
            ]

    @cached_property
    def parcels(self):
        with TemporaryDirectory(prefix="nih2mne-roi-morph-") as directory:
            Path(directory, "fsaverage").symlink_to(self.fsaverage, target_is_directory=True)
            Path(directory, "target").symlink_to(self.subject_dir, target_is_directory=True)
            labels = mne.morph_labels(self.labels, "target", subjects_dir=directory)
        surfaces = {
            hemi: _surface_geometry(self.subject_dir / "surf" / f"{hemi}.white")
            for hemi in _HEMISPHERES
        }
        parcels = {}
        for label in labels:
            vertices, areas, normals = surfaces[label.hemi]
            indices = label.vertices
            record = {"hemisphere": label.hemi, "vertex_count": len(indices)}
            center = orientation = None
            if len(indices) and areas[indices].sum() > 0:
                weights = areas[indices]
                points = vertices[indices]
                mean = np.average(points, axis=0, weights=weights)
                center = points[np.argmin(np.linalg.norm(points - mean, axis=1))]
                normal = np.average(normals[indices], axis=0, weights=weights)
                norm = np.linalg.norm(normal)
                if norm > 1e-10:
                    orientation = normal / norm
            parcels[label.name] = {**record, "centroid_m": center, "orientation": orientation}
        return parcels


def _find_anatomy(args):
    subject_dir = (
        args.subjects_dir or args.bids_root / "derivatives" / "freesurfer" / "subjects"
    ) / (args.fs_subject or f"sub-{args.subject}")
    env_subjects_dir = os.environ.get("SUBJECTS_DIR")
    if args.subjects_dir is None and not subject_dir.is_dir() and env_subjects_dir:
        subject_dir = Path(env_subjects_dir).expanduser().absolute() / subject_dir.name
    fsaverage = args.fsaverage_dir or subject_dir.parent / "fsaverage"
    if args.fsaverage_dir is None and not (fsaverage / "label" / f"lh.{_ATLAS}.annot").is_file():
        if env_subjects_dir:
            fsaverage = Path(env_subjects_dir).expanduser().absolute() / "fsaverage"
    return _Anatomy(subject_dir, fsaverage)


def _device_geometry(info, head_mri):
    device_head = _as_rigid_transform(info["dev_head_t"], _DEVICE_FRAME, _HEAD_FRAME, "Device–head transform")
    head_device = invert_transform(device_head)
    mri_device = combine_transforms(invert_transform(head_mri), head_device, "mri", "meg")
    helmet = mne.get_meg_helmet_surf(info)
    if helmet["coord_frame"] != _HEAD_FRAME:
        raise ValueError("The MNE helmet mesh was not returned in head coordinates")
    mesh = {
        "vertices_m": apply_trans(head_device, helmet["rr"]).tolist(),
        "triangles": helmet["tris"].tolist(),
    }
    return mri_device, device_head, mesh


def _transform_parcels(parcels, mri_device):
    result = {}
    for name, parcel in parcels.items():
        center = parcel["centroid_m"]
        orientation = parcel["orientation"]
        result[name] = {
            **parcel,
            "centroid_m": apply_trans(mri_device, center).tolist() if center is not None else None,
            "orientation": (
                apply_trans(mri_device, orientation, move=False).tolist()
                if orientation is not None else None
            ),
        }
    if not any(item["centroid_m"] is not None for item in result.values()):
        raise ValueError("The morphed atlas has no usable parcel centroids")
    return result


def _atomic_write(path, content, *, overwrite=False):
    """Publish a complete file, using an exclusive link for no-overwrite writes."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".roi-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(content, encoding="utf-8")
        if overwrite:
            temporary.replace(path)
        else:
            os.link(temporary, path)


def _ensure_dataset_description(root):
    path = root / "dataset_description.json"
    if not path.exists():
        description = {
            "Name": "SIM",
            "BIDSVersion": BIDS_VERSION,
            "DatasetType": "derivative",
            "GeneratedBy": [{"Name": "all_roi_plotter", "Version": _VERSION}],
        }
        try:
            _atomic_write(path, json.dumps(description, indent=2) + "\n")
        except FileExistsError:
            pass
    existing = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(existing, dict) or existing.get("DatasetType") != "derivative":
        raise ValueError(f"Expected a derivative dataset description at {path}")


def _is_vector(value):
    array = np.asarray(value, dtype=float)
    return array.shape == (3,) and np.isfinite(array).all()


def _load_locations(path):
    try:
        with path.open(encoding="utf-8") as stream:
            document = yaml.load(stream, Loader=_YAML_LOADER)
        if (
            not isinstance(document, dict)
            or document.get("schema_version") != _SCHEMA_VERSION
            or document.get("coordinate_frame") != "meg_device"
            or document.get("units") != "m"
            or document.get("atlas") != _ATLAS
        ):
            raise ValueError("Unsupported parcel location schema, atlas, or coordinate frame")
        entities = document["entities"]
        if not isinstance(entities, dict) or not isinstance(entities.get("subject"), str):
            raise ValueError("Missing recording subject")
        vertices = np.asarray(document["helmet"]["vertices_m"], dtype=float)
        triangles = np.asarray(document["helmet"]["triangles"])
        if (
            vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all()
            or triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
            or not np.issubdtype(triangles.dtype, np.integer)
            or triangles.min() < 0 or triangles.max() >= len(vertices)
        ):
            raise ValueError("Invalid helmet mesh")
        parcels = document["parcels"]
        if not isinstance(parcels, dict) or not parcels:
            raise ValueError("Missing parcels")
        has_centroid = False
        for name, parcel in parcels.items():
            hemisphere = parcel["hemisphere"]
            center, orientation = parcel["centroid_m"], parcel["orientation"]
            if hemisphere not in _HEMISPHERES or not name.endswith(f"-{hemisphere}"):
                raise ValueError(f"Invalid hemisphere for {name}")
            if center is not None:
                if not _is_vector(center):
                    raise ValueError(f"Invalid centroid for {name}")
                has_centroid = True
            if orientation is not None:
                if center is None or not _is_vector(orientation) or not np.isclose(np.linalg.norm(orientation), 1):
                    raise ValueError(f"Invalid unit orientation for {name}")
        if not has_centroid:
            raise ValueError("No usable parcel centroids")
    except (OSError, yaml.YAMLError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(f"{path}: {error}") from error
    return document


def _reuse_locations(output, metadata, labels):
    try:
        previous = _load_locations(output)
        parcels = previous.pop("parcels")
        if previous != metadata or parcels.keys() != {label.name for label in labels}:
            raise ValueError("saved locations do not match the current inputs")
    except ValueError as error:
        raise ValueError(f"Cannot reuse {output}: {error}. Use --overwrite to regenerate it.") from error
    _LOGGER.info("Reused %s", output)


def _generate_recording(args, recording, anatomy):
    extra_params = {"system_clock": "ignore"} if recording.extension == ".ds" else {}
    raw = read_raw_bids(recording, extra_params=extra_params)
    try:
        head_mri, source = _head_mri_transform(
            recording, raw, anatomy, args.trans, args.mri_json, args.t1w,
        )
        mri_device, device_head, helmet = _device_geometry(raw.info, head_mri)
    finally:
        raw.close()
    metadata = {
        "schema_version": _SCHEMA_VERSION,
        "generator_version": _VERSION,
        "mne_version": mne.__version__,
        "coordinate_frame": "meg_device",
        "units": "m",
        "atlas": _ATLAS,
        "entities": {
            key: value for key, value in recording.entities.items()
            if value is not None and key != "split"
        },
        "source_recording": _display_path(recording.fpath, args.bids_root),
        "freesurfer_subject": anatomy.subject_dir.name,
        "anatomy_inputs_sha256": anatomy.fingerprints,
        "coregistration": source,
        "device_to_head": device_head["trans"].tolist(),
        "helmet": helmet,
    }
    output = _output_path(recording)
    if not args.overwrite and output.exists():
        _reuse_locations(output, metadata, anatomy.labels)
        return
    document = {**metadata, "parcels": _transform_parcels(anatomy.parcels, mri_device)}
    try:
        _atomic_write(output, yaml.safe_dump(document, sort_keys=False), overwrite=args.overwrite)
    except FileExistsError:
        _reuse_locations(output, metadata, anatomy.labels)
    else:
        _LOGGER.info("Wrote %s using %s coregistration", output, source["method"])


def _generate(args):
    recordings, invalid = _discover_recordings(
        args.bids_root, args.subject, args.session, args.task, args.run,
    )
    if args.trans is not None and (len(recordings) != 1 or invalid):
        raise ValueError("--trans requires exactly one selected MEG recording")
    for message in invalid:
        _LOGGER.error("%s", message)
    if not recordings:
        return 1
    anatomy = _find_anatomy(args)
    _ensure_dataset_description(_sim_root(args.bids_root))
    failures = 0
    for recording in recordings:
        try:
            _generate_recording(args, recording, anatomy)
        except Exception as error:
            _LOGGER.error("%s: %s", recording.fpath, error)
            failures += 1
    _LOGGER.info(
        "Completed %d of %d recordings", len(recordings) - failures, len(recordings) + len(invalid),
    )
    return int(bool(failures or invalid))


def _group_helmets(documents):
    """Group recordings with equivalent device-frame meshes."""
    groups = []
    for document in documents:
        vertices = np.asarray(document["helmet"]["vertices_m"])
        triangles = np.asarray(document["helmet"]["triangles"])
        for ref_vertices, ref_triangles, records in groups:
            if (
                np.array_equal(triangles, ref_triangles) and vertices.shape == ref_vertices.shape
                and np.allclose(vertices, ref_vertices, rtol=0, atol=_HELMET_TOLERANCE_M)
            ):
                records.append(document)
                break
        else:
            groups.append((vertices, triangles, [document]))
    return groups


def _parcel_subjects(records, parcel_id):
    by_subject = {}
    for record in records:
        parcel = record["parcels"].get(parcel_id)
        if parcel is not None and parcel["centroid_m"] is not None:
            by_subject.setdefault(record["entities"]["subject"], []).append(parcel)
    return by_subject


def _parcel_points(subjects):
    groups = [[p["centroid_m"] for p in parcels] for parcels in subjects]
    points = np.array([point for group in groups for point in group]).reshape(-1, 3)
    means = np.array([np.mean(group, axis=0) for group in groups]).reshape(-1, 3)
    return points, means


def _mean_direction(vectors):
    if vectors:
        vector = np.mean(vectors, axis=0)
        length = np.linalg.norm(vector)
        if length > 1e-10:
            return vector / length
    return None


def _parcel_directions(subjects):
    directions = [
        _mean_direction([p["orientation"] for p in parcels if p["orientation"] is not None])
        for parcels in subjects
    ]
    return directions, _mean_direction([d for d in directions if d is not None])


def _mean_sd(subject_means):
    """Return the subject-weighted mean and sample SD along device X, Y, Z."""
    mean = subject_means.mean(axis=0)
    if len(subject_means) == 1:
        return mean, None
    sd = subject_means.std(axis=0, ddof=1)
    sd[np.ptp(subject_means, axis=0) == 0] = 0
    return mean, sd


def _contralateral(parcel_id):
    name, hemisphere = parcel_id.rsplit("-", 1)
    return f"{name}-{'rh' if hemisphere == 'lh' else 'lh'}"


def _dashboard_window(groups):
    from nih2mne.GUI.qt_compat import QtCore, QtWidgets

    from vtkmodules.vtkRenderingCore import vtkPointPicker
    import pyvista as pv
    from pyvistaqt import QtInteractor

    class Dashboard(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("MEG Parcel Locations")
            self.resize(1040, 800)
            panel = QtWidgets.QWidget()
            self.setCentralWidget(panel)
            layout = QtWidgets.QVBoxLayout(panel)
            selectors = QtWidgets.QFormLayout()
            layout.addLayout(selectors)
            self.helmet = QtWidgets.QComboBox()
            self.helmet.addItems([
                f"Geometry {index} ({len(records)} recordings)"
                for index, (_, _, records) in enumerate(groups, start=1)
            ])
            if len(groups) > 1:
                selectors.addRow("MEG helmet", self.helmet)
            self.parcel = QtWidgets.QComboBox()
            self.parcel.addItems(sorted({
                name for _, _, records in groups for record in records for name in record["parcels"]
            }))
            selectors.addRow("Parcel", self.parcel)

            filters = QtWidgets.QHBoxLayout()
            self.filters = {}
            for key in ("session", "task", "run"):
                selector = QtWidgets.QComboBox()
                selector.addItem("All", "all")
                values = {
                    record["entities"].get(key) for _, _, records in groups for record in records
                }
                for value in sorted(values, key=lambda value: (value is None, str(value))):
                    selector.addItem(str(value) if value is not None else "Unspecified", value)
                self.filters[key] = selector
                filters.addWidget(QtWidgets.QLabel(key.capitalize()))
                filters.addWidget(selector)
                selector.currentIndexChanged.connect(self.update_points)
            filters.addStretch()
            layout.addLayout(filters)

            options = QtWidgets.QHBoxLayout()
            self.opposite = QtWidgets.QCheckBox("Show contralateral parcel")
            self.bounds = QtWidgets.QCheckBox("Show mean and 1 SD ellipsoid")
            options.addWidget(self.opposite)
            options.addWidget(self.bounds)
            self.arrows = QtWidgets.QCheckBox("Show orientation arrows")
            options.addWidget(self.arrows)
            options.addStretch()
            layout.addLayout(options)
            self.status = QtWidgets.QLabel()
            self.status.setWordWrap(True)
            layout.addWidget(self.status)

            self.plotter = QtInteractor(panel)
            layout.addWidget(self.plotter.interactor, stretch=1)
            self.plotter.set_background("#151e29")
            self.plotter.add_axes(xlabel="Device X", ylabel="Device Y", zlabel="Device Z")
            self.roi_actors = []
            self.hover_picker = vtkPointPicker()
            self.hover_picker.PickFromListOn()
            self.plotter.interactor.installEventFilter(self)
            self.helmet.currentIndexChanged.connect(self.update_helmet)
            self.parcel.currentIndexChanged.connect(self.update_points)
            self.opposite.toggled.connect(self.update_points)
            self.arrows.toggled.connect(self.update_points)
            self.bounds.toggled.connect(self.update_points)
            self.update_helmet()

        def eventFilter(self, widget, event):
            if event.type() == QtCore.QEvent.Type.ToolTip and widget is self.plotter.interactor:
                width, height = self.plotter.render_window.GetSize()
                pos = event.pos()
                x = pos.x() * width / max(1, widget.width())
                y = height - 1 - pos.y() * height / max(1, widget.height())
                label = self.hover_label(x, y)
                if label:
                    region = QtCore.QRect(pos.x() - 2, pos.y() - 2, 5, 5)
                    QtWidgets.QToolTip.showText(event.globalPos(), label, widget, region)
                else:
                    QtWidgets.QToolTip.hideText()
                    event.ignore()
                return True
            return super().eventFilter(widget, event)

        def hover_label(self, x, y):
            width, height = self.plotter.render_window.GetSize()
            self.hover_picker.SetTolerance(5 / max(1, np.hypot(width, height)))
            if self.hover_picker.Pick(x, y, 0, self.plotter.renderer):
                index = self.hover_picker.GetPointId()
                if index >= 0:
                    labels = self.hover_picker.GetDataSet().GetPointData().GetAbstractArray("hover_label")
                    return labels.GetValue(index)
            return None

        def update_helmet(self):
            vertices, triangles, _ = groups[self.helmet.currentIndex()]
            faces = np.column_stack((np.full(len(triangles), 3), triangles))
            mesh = pv.PolyData(vertices * 1000, faces.ravel())
            self.plotter.add_mesh(
                mesh, name="helmet", color="#a6b6c8", opacity=0.18,
                smooth_shading=True, reset_camera=False, pickable=False,
            )
            self.update_points()
            self.plotter.view_isometric()
            self.plotter.reset_camera()

        def update_points(self):
            QtWidgets.QToolTip.hideText()
            self.hover_picker.InitializePickList()
            for actor in self.roi_actors:
                self.plotter.remove_actor(actor, reset_camera=False, render=False)
            self.roi_actors.clear()
            _, _, records = groups[self.helmet.currentIndex()]
            filtered = [
                record for record in records
                if all(
                    selector.currentIndex() == 0 or selector.currentData() == record["entities"].get(key)
                    for key, selector in self.filters.items()
                )
            ]
            selected = self.parcel.currentText()
            captions = [self.draw_parcel(filtered, selected, "#45c8ff", "#1683ad", "Selected")]
            if self.opposite.isChecked():
                counterpart = _contralateral(selected)
                if self.parcel.findText(counterpart) >= 0:
                    captions.append(self.draw_parcel(filtered, counterpart, "#ffaf65", "#bd702f", "Contralateral"))
                else:
                    captions.append(f"No exact atlas match for {counterpart}")
            self.status.setText("  |  ".join(captions))
            self.plotter.render()

        def draw_parcel(self, records, parcel_id, color, mean_color, label):
            subjects = _parcel_subjects(records, parcel_id)
            points, subject_means = _parcel_points(subjects.values())
            if not len(points):
                return f"{label} {parcel_id} · No locations for these filters"
            cloud = pv.PolyData(points * 1000)
            cloud.point_data["hover_label"] = [
                f"sub-{subject} ({parcel_id})" for subject, parcels in subjects.items()
                for _ in parcels
            ]
            actor = self.plotter.add_points(
                cloud, color=color, opacity=0.60, point_size=10,
                render_points_as_spheres=True, reset_camera=False, render=False,
            )
            self.roi_actors.append(actor)
            self.hover_picker.AddPickList(actor)
            count = len(subject_means)
            caption = f"{label} {parcel_id} · {count} subjects · {len(points)} recordings"
            if self.arrows.isChecked():
                directions, group_direction = _parcel_directions(subjects.values())
                if count > 1:
                    for center, direction in zip(subject_means, directions):
                        if direction is not None:
                            self.draw_arrow(center, direction, color, 0.03)
                if group_direction is not None:
                    self.draw_arrow(subject_means.mean(axis=0), group_direction, mean_color, 0.06)
                else:
                    caption += " · Group orientation unavailable"
                missing = sum(direction is None for direction in directions)
                if missing:
                    caption += f" · Subjects without orientation: {missing}"
            if self.bounds.isChecked():
                mean, sd = _mean_sd(subject_means)
                self.roi_actors.append(self.plotter.add_mesh(
                    pv.Sphere(radius=2.5, center=mean * 1000), color=mean_color,
                    reset_camera=False, render=False,
                ))
                if sd is None:
                    return f"{caption} · At least two subjects are needed for SD."
                active = np.flatnonzero(sd)
                if len(active) == 0:
                    return f"{caption} · Zero spread across subjects."
                if len(active) == 1:
                    mesh = pv.Line((mean - sd) * 1000, (mean + sd) * 1000)
                elif len(active) == 2:
                    angles = np.linspace(0, 2 * np.pi, 100, endpoint=False)
                    ring = np.zeros((len(angles), 3))
                    ring[:, active] = np.column_stack((np.cos(angles), np.sin(angles)))
                    mesh = pv.PolyData((mean + ring * sd) * 1000,
                                       np.r_[len(ring), np.arange(len(ring))])
                else:
                    mesh = pv.Sphere(radius=1)
                    mesh.points = (mean + mesh.points * sd) * 1000
                self.roi_actors.append(self.plotter.add_mesh(
                    mesh, color=mean_color, opacity=0.35,
                    reset_camera=False, render=False,
                ))
            return caption

        def draw_arrow(self, center, direction, color, shaft_radius):
            arrow = pv.Arrow(start=center * 1000, direction=direction, scale=12,
                             shaft_radius=shaft_radius, tip_radius=shaft_radius * 2.5)
            self.roi_actors.append(self.plotter.add_mesh(
                arrow, color=color, reset_camera=False, render=False,
            ))

        def closeEvent(self, event):
            self.plotter.close()
            super().closeEvent(event)

    return Dashboard()


def _view(bids_root):
    root = _sim_root(bids_root)
    paths = sorted(root.glob(f"sub-*/**/meg/*_{_OUTPUT_SUFFIX}.yml"))
    documents = []
    for path in paths:
        try:
            documents.append(_load_locations(path))
        except ValueError as error:
            _LOGGER.warning("%s", error)
    if not documents:
        raise FileNotFoundError(f"No usable parcel locations in {root}. Run generate first.")

    from nih2mne.GUI.qt_compat import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = _dashboard_window(_group_helmets(documents))
    window.show()
    return app.exec()


def _absolute_path(value):
    return Path(value).expanduser().absolute()


def main(argv=None):
    """Run the parcel generator or open the viewer."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate parcel locations for one subject")
    view = commands.add_parser("view", help="View saved parcel locations across subjects")
    for command in (generate, view):
        command.add_argument("--bids-root", required=True, type=_absolute_path)
    generate.add_argument("--subject", required=True, help="BIDS subject ID, with or without sub-")
    generate.add_argument("--session", help="BIDS session ID, with or without ses-")
    generate.add_argument("--task", help="BIDS task label")
    generate.add_argument("--run", type=int, help="BIDS run number")
    generate.add_argument("--subjects-dir", type=_absolute_path, help="FreeSurfer SUBJECTS_DIR override")
    generate.add_argument("--fs-subject", help="FreeSurfer subject directory name override")
    generate.add_argument(
        "--fsaverage-dir", type=_absolute_path, help="fsaverage directory containing aparc_sub",
    )
    anatomy = generate.add_mutually_exclusive_group()
    anatomy.add_argument(
        "--mri-json", type=_absolute_path, help="Exact BIDS T1w sidecar for landmark fallback",
    )
    anatomy.add_argument("--t1w", type=_absolute_path, help="BIDS T1w image for landmark fallback")
    generate.add_argument(
        "--trans", type=_absolute_path, help="Head–MRI transform FIF override for a single recording",
    )
    generate.add_argument("--overwrite", action="store_true", help="Replace existing parcel location YAMLs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if not args.bids_root.is_dir():
            raise FileNotFoundError(f"BIDS root does not exist: {args.bids_root}")
        if args.command == "view":
            return _view(args.bids_root)
        args.subject = _bids_label(args.subject, "sub-")
        if args.session is not None:
            args.session = _bids_label(args.session, "ses-")
        if args.task is not None:
            args.task = _bids_label(args.task, "task-")
        if args.run is not None and args.run < 0:
            raise ValueError("--run must be a nonnegative integer")
        if args.fs_subject is not None and (
            Path(args.fs_subject).name != args.fs_subject or args.fs_subject in {"", ".", ".."}
        ):
            raise ValueError("--fs-subject must be a directory name")
        return _generate(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        _LOGGER.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
