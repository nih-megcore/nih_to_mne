"""Regression coverage for per-recording coregistration and ROI statistics."""

from pathlib import Path
from types import SimpleNamespace
import json

import mne
from mne.transforms import Transform, apply_trans
from mne_bids import BIDSPath
import nibabel as nib
import numpy as np
import pytest
import yaml

from nih2mne.utilities import all_roi_plotter as roi


def _recording(root, **entities):
    defaults = {
        "root": root, "subject": "01", "task": "rest", "datatype": "meg",
        "suffix": "meg", "extension": ".fif",
    }
    defaults.update(entities)
    bids_path = BIDSPath(**defaults)
    path = bids_path.directory / bids_path.basename
    path.parent.mkdir(parents=True, exist_ok=True)
    if bids_path.extension == ".ds":
        path.mkdir()
    else:
        path.touch()
    return bids_path


def _preprocessing_transform(source_recording, **overrides):
    entities = {
        key: getattr(source_recording, key) for key in
        ("subject", "session", "task", "acquisition", "run", "recording")
    }
    entities.update(overrides)
    bids_path = BIDSPath(
        root=Path(source_recording.root) / "derivatives" / "preprocessing",
        datatype="meg", suffix="trans", extension=".fif", check=False, **entities,
    )
    output = bids_path.directory / bids_path.basename
    output.parent.mkdir(parents=True, exist_ok=True)
    mne.write_trans(output, Transform("head", "mri"), verbose=False)
    return output


def test_recording_discovery_skips_derivatives_noise_and_later_splits(tmp_path):
    single = _recording(tmp_path, extension=".ds")
    split = _recording(tmp_path, session="02", run="01", split="01")
    _recording(tmp_path, session="02", run="01", split="02")
    _recording(tmp_path, session="02", run=2)
    _recording(tmp_path, session="02", run=3, split=2)
    _recording(tmp_path, task="noise")
    _recording(tmp_path / "derivatives" / "test", session="02", run=1)
    recordings, invalid = roi._discover_recordings(tmp_path, "01")
    assert len(recordings) == 3
    assert len(invalid) == 1 and "missing first split" in invalid[0]
    selected, invalid = roi._discover_recordings(tmp_path, "01", run=1)
    assert not invalid and [item.fpath for item in selected] == [split.fpath]
    assert single.fpath in [item.fpath for item in recordings]
    assert roi._output_path(split).relative_to(tmp_path).as_posix() == (
        "derivatives/SIM/sub-01/ses-02/meg/sub-01_ses-02_task-rest_run-01_parcel_centroid_loc.yml"
    )


def test_preprocessing_transform_matches_all_entities_and_takes_priority(tmp_path):
    recording = _recording(tmp_path, session="01", run=1, acquisition="ctf", recording="primary")
    for entities in (
        {"session": "02"}, {"session": None}, {"run": 2}, {"task": "other"},
        {"acquisition": "other"}, {"recording": None},
    ):
        _preprocessing_transform(recording, **entities)
    assert roi._find_preprocessing_transform(recording) is None
    expected = _preprocessing_transform(recording)
    assert roi._find_preprocessing_transform(recording) == expected
    transform, source = roi._head_mri_transform(
        recording, raw=None, anatomy=None, mri_json=tmp_path / "unused.json",
    )
    assert source["method"] == "fif"
    assert source["path"] == expected.relative_to(tmp_path).as_posix()
    np.testing.assert_allclose(transform["trans"], np.eye(4))
    expected.write_bytes(bytes(16))
    with pytest.raises(ValueError, match="Could not read head–MRI transform"):
        roi._head_mri_transform(recording, raw=None, anatomy=None)


def test_landmark_fallback_uses_exact_mri_json_and_fits_in_surface_ras(tmp_path):
    recording = _recording(tmp_path, session="meg", run=1)
    data = np.zeros((16, 16, 16), dtype=np.float32)
    scanner_ras = np.diag([2.0, 3.0, 4.0, 1.0])
    scanner_ras[:3, 3] = [20, -30, 40]
    freesurfer_t1 = tmp_path / "subject" / "mri" / "T1.mgz"
    freesurfer_t1.parent.mkdir(parents=True)
    nib.save(nib.MGHImage(data, scanner_ras), freesurfer_t1)
    header = nib.load(freesurfer_t1).header
    voxels = np.array([[8, 12, 7], [2, 5, 8], [13, 5, 9]])
    # The NIfTI voxel indices are offset from their FreeSurfer equivalents.
    offset = np.array([2, 1, 3])
    nifti_affine = scanner_ras.copy()
    nifti_affine[:3, 3] += scanner_ras[:3, :3] @ offset
    anat = tmp_path / "sub-01" / "ses-mri" / "anat"
    anat.mkdir(parents=True)
    for label, coordinates in (("selected", voxels), ("other", voxels + 3)):
        base = anat / f"sub-01_ses-mri_acq-{label}_T1w"
        nib.save(nib.Nifti1Image(data, nifti_affine), base.with_suffix(".nii.gz"))
        base.with_suffix(".json").write_text(json.dumps({
            "AnatomicalLandmarkCoordinates": dict(zip(("NAS", "LPA", "RPA"), coordinates.tolist())),
        }))
    expected = np.array([[0, -1, 0, .01], [1, 0, 0, .02], [0, 0, 1, .03], [0, 0, 0, 1]])
    surface_ras_m = apply_trans(header.get_vox2ras_tkr(), voxels + offset) / 1000
    head = apply_trans(np.linalg.inv(expected), surface_ras_m)
    montage = mne.channels.make_dig_montage(nasion=head[0], lpa=head[1], rpa=head[2], coord_frame="head")
    raw = SimpleNamespace(get_montage=lambda: montage)
    anatomy = SimpleNamespace(subject_dir=freesurfer_t1.parent.parent)
    selected = anat / "sub-01_ses-mri_acq-selected_T1w.json"
    transform, source = roi._head_mri_transform(recording, raw, anatomy, mri_json=selected)
    np.testing.assert_allclose(transform["trans"], expected, atol=1e-8)
    assert source["mri_json"] == selected.relative_to(tmp_path).as_posix()
    assert source["method"] == "landmarks"
    assert roi._find_preprocessing_transform(recording) is None

    with pytest.raises(ValueError, match="--mri-json"):
        roi._select_mri(tmp_path, "01")
    qa = tmp_path / "derivatives" / "megQA" / "sub-01.yml"
    qa.parent.mkdir(parents=True)
    qa.write_text(yaml.safe_dump({
        "schema_version": 1, "subject": "sub-01", "bids_root": str(tmp_path),
        "mri": str(selected.with_suffix(".nii.gz")), "meg_list": [],
    }))
    assert roi._select_mri(tmp_path, "01")[1] == selected

    selected.write_text(json.dumps({"AnatomicalLandmarkCoordinates": {"NAS": [1, 2, 3]}}))
    with pytest.raises(ValueError, match="NAS, LPA, and RPA"):
        roi._head_mri_transform(recording, raw, anatomy, mri_json=selected)


def test_device_transform_and_orientation_use_the_same_rotation(monkeypatch):
    head_mri = Transform("head", "mri", [[0, 1, 0, -.02], [-1, 0, 0, .01], [0, 0, 1, -.03], [0, 0, 0, 1]])
    device_head = Transform("meg", "head", [[1, 0, 0, -.02], [0, 1, 0, .04], [0, 0, 1, .05], [0, 0, 0, 1]])
    monkeypatch.setattr(mne, "get_meg_helmet_surf", lambda info: {
        "rr": np.array([[.03, .06, .09], [.04, .02, .05], [.08, .05, .02]]),
        "tris": np.array([[0, 1, 2]]), "coord_frame": device_head["to"],
    })
    mri_device, _, helmet = roi._device_geometry({"dev_head_t": device_head}, head_mri)
    np.testing.assert_allclose(helmet["vertices_m"][0], [.05, .02, .04], atol=1e-15)
    parcel = roi._transform_parcels({
        "parcel-lh": {"centroid_m": [.02, 0, .01], "orientation": [1, 0, 0]},
    }, mri_device)["parcel-lh"]
    np.testing.assert_allclose(parcel["centroid_m"], [.03, 0, -.01], atol=1e-15)
    np.testing.assert_allclose(parcel["orientation"], [0, 1, 0])


def test_surface_vertex_centroid_and_average_normal(tmp_path, monkeypatch):
    vertices = np.array([[0.0, 0, 0], [6, 0, 0], [1, 3, 0]])
    white = tmp_path / "white"
    mne.write_surface(white, vertices, np.array([[0, 1, 2]]))
    geometry = roi._surface_geometry(white)
    np.testing.assert_allclose(geometry[1], [3, 3, 3])
    label = mne.Label(np.arange(3), hemi="lh", name="parcel-lh", subject="fsaverage")
    anatomy = roi._Anatomy.__new__(roi._Anatomy)
    anatomy.subject_dir = anatomy.fsaverage = tmp_path
    anatomy.labels = [label]
    monkeypatch.setattr(mne, "morph_labels", lambda *args, **kwargs: [label])
    monkeypatch.setattr(roi, "_surface_geometry", lambda path: geometry)
    parcel = anatomy.parcels["parcel-lh"]
    np.testing.assert_allclose(parcel["centroid_m"], [.001, .003, 0])
    np.testing.assert_allclose(parcel["orientation"], [0, 0, 1])


def _document(subject, point, parcel="parcel-lh"):
    return {
        "schema_version": 1, "coordinate_frame": "meg_device", "units": "m", "atlas": "aparc_sub",
        "entities": {"subject": subject}, "helmet": {
            "vertices_m": [[0, 0, 0], [.1, 0, 0], [0, .1, 0]], "triangles": [[0, 1, 2]],
        }, "parcels": {
            parcel: {"hemisphere": parcel[-2:], "centroid_m": point, "orientation": [0, 0, 1]},
        },
    }


def test_yaml_round_trip_and_atomic_no_clobber(tmp_path):
    output = tmp_path / "parcel_centroid_loc.yml"
    document = _document("01", [.01, .02, .03])
    roi._atomic_write(output, yaml.safe_dump(document))
    assert roi._load_locations(output) == document
    metadata = {key: value for key, value in document.items() if key != "parcels"}
    labels = [SimpleNamespace(name="parcel-lh")]
    roi._reuse_locations(output, metadata, labels)
    with pytest.raises(FileExistsError):
        roi._atomic_write(output, "partial")
    assert roi._load_locations(output) == document
    with pytest.raises(ValueError, match="--overwrite"):
        roi._reuse_locations(output, {**metadata, "mne_version": "changed"}, labels)
    roi._atomic_write(output, "partial", overwrite=True)
    with pytest.raises(ValueError, match="schema"):
        roi._load_locations(output)


def test_mean_sd_uses_equal_subject_weights():
    records = [
        _document("01", [.0, .0, .0]), _document("01", [.02, .0, .0]),
        _document("02", [.0, .01, .0]), _document("03", [.0, .0, .01]),
        _document("04", [.0, .0, .0]),
    ]
    points, subject_means = roi._parcel_points(roi._parcel_subjects(records, "parcel-lh").values())
    assert len(points) == 5 and len(subject_means) == 4
    mean, sd = roi._mean_sd(subject_means)
    np.testing.assert_allclose(mean, [.0025, .0025, .0025])
    np.testing.assert_allclose(sd, [.005, .005, .005])
    assert roi._mean_sd(subject_means[:1])[1] is None
    for delta in ([0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 2, 3]):
        pair = np.array([[0, 0, 0], delta])
        np.testing.assert_allclose(roi._mean_sd(pair)[1], np.array(delta) / np.sqrt(2))
    other = roi._contralateral("parcel-lh")
    assert other == "parcel-rh"
    assert roi._contralateral(other) == "parcel-lh"
    assert not len(roi._parcel_points(roi._parcel_subjects(records, other).values())[0])
    assert len(roi._group_helmets(records)) == 1
    records[-1]["helmet"]["vertices_m"][0][2] += .01
    assert len(roi._group_helmets(records)) == 2



def test_orientation_averages_and_cancellation():
    records = [_document(sub, [i, 0, 0]) for i, sub in enumerate(["1", "1", "2", "3"])]
    for record, vector in zip(records, [[1, 0, 0], [1, 0, 0], [0, 1, 0], None]):
        record["parcels"]["parcel-lh"]["orientation"] = vector
    subjects = list(roi._parcel_subjects(records, "parcel-lh").values())
    np.testing.assert_allclose(roi._parcel_points(subjects)[1][:, 0], [.5, 2, 3])
    directions, group = roi._parcel_directions(subjects)
    assert directions[-1] is None
    np.testing.assert_allclose(group, np.array([1, 1, 0]) / np.sqrt(2))
    np.testing.assert_allclose(roi._parcel_directions(subjects[:1])[1], [1, 0, 0])
    subjects[1][0]["orientation"] = [-1, 0, 0]
    assert roi._parcel_directions(subjects)[1] is None
    subjects[0][0]["orientation"] = [-1, 0, 0]
    assert roi._parcel_directions(subjects)[0][0] is None
