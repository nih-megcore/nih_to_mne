"""Regression tests for run-level QA artifacts and plot inputs."""

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import mne
from mne_bids import get_bids_path_from_fname
import nibabel as nib
import numpy as np
import pytest

from nih2mne.bids_templates import ArtifactRecord, FilterSpec, MEGDerivativeTemplate
from nih2mne.dataQA import analysis_images


@pytest.fixture
def analysis(tmp_path):
    script = tmp_path / "task_v1.py"
    script.write_text(
        'recipe = FilterSpec(l_freq=1, h_freq=40)\n'
        'template = MEGDerivativeTemplate(primary, project="QAStudy", filter_spec=recipe)\n'
        'artifacts = template.evaluate()\n'
        'load_or_make(artifacts["bem"], build_bem, save_bem, logger)\n'
        'transform = template.artifact("trans", run="09")\n'
        'load_or_make(transform, build_trans, save_trans, logger)\n'
        'raise AssertionError("The processing script must never run")\n'
    )
    spec, script_hash = analysis_images.load_qa_script(script)
    dataset = (
        tmp_path / "bids" / "sub-01" / "ses-02" / "meg"
        / "sub-01_ses-02_task-task_acq-test_run-03_recording-main_meg.ds"
    )
    dataset.mkdir(parents=True)
    return spec, script_hash, dataset


def test_qa_paths_preserve_run_entities_and_script_configuration(tmp_path, analysis):
    spec, script_hash, dataset = analysis
    primary = get_bids_path_from_fname(dataset, check=False)
    template = MEGDerivativeTemplate(primary, project=spec.project, filter_spec=FilterSpec(1, 40))
    paths = analysis_images.qa_image_paths(template)
    assert {path.parent for path in paths.values()} == {
        tmp_path / "bids/derivatives/QAStudy/QAfiles/sub-01/ses-02/meg"
    }
    assert {path.name for path in paths.values()} == {
        f"sub-01_ses-02_task-task_acq-test_run-03_proc-filt1to40_recording-main_desc-{desc}_meg.png"
        for desc in ("qaBem", "qaCoreg", "qaParc", "qaPsd")
    }
    record = analysis_images._resolve_artifact(spec, template, "trans")
    assert "run-09" in record.path.name
    spec.script.write_text(spec.script.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="script changed"):
        analysis_images.load_qa_script(spec.script, script_hash)


def test_psd_trims_only_the_terminal_zero_samples(tmp_path, monkeypatch):
    matplotlib.use("Agg")
    info = mne.create_info(["MEG1", "MEG2"], sfreq=160, ch_types="mag")
    rng = np.random.default_rng(42)
    data = rng.standard_normal((2, 15000)) * 1e-12
    data[:, 100:140] = 0
    data[:, 5000:] = 0
    data[0, 4999] = 0
    raw = mne.io.RawArray(data, info, first_samp=100)
    original_compute_psd = mne.io.RawArray.compute_psd
    checked = []

    def inspect_cropped(self, *args, **kwargs):
        assert self.n_times == 5000
        assert self.first_samp == 100
        assert kwargs["fmax"] == 80
        np.testing.assert_array_equal(self.get_data(), data[:, :5000])
        checked.append(True)
        return original_compute_psd(self, *args, **kwargs)

    monkeypatch.setattr(mne.io.RawArray, "compute_psd", inspect_cropped)
    fig = analysis_images._render_psd(raw)
    output = tmp_path / "psd.png"
    analysis_images._save_png(fig, output)
    assert output.read_bytes().startswith(b"\x89PNG")
    assert checked == [True]
    assert raw.n_times == 15000
    empty = mne.io.RawArray(np.zeros((2, 80)), info)
    with pytest.raises(ValueError, match="All selected MEG samples are zero"):
        analysis_images._render_psd(empty)


def test_bem_plot_uses_solution_mesh_in_mri_coordinates(tmp_path):
    matplotlib.use("Agg")
    from mne._fiff.constants import FIFF
    from mne.surface import _get_ico_surface

    fs_subject = tmp_path / "subjects" / "sub-01"
    mri_dir = fs_subject / "mri"
    mri_dir.mkdir(parents=True)
    nib.save(nib.MGHImage(np.ones((64, 64, 64), dtype=np.float32), np.eye(4)),
             mri_dir / "T1.mgz")
    surf = _get_ico_surface(2)
    surface = dict(
        rr=surf["rr"] * 0.022, tris=surf["tris"],
        id=FIFF.FIFFV_BEM_SURF_ID_BRAIN, coord_frame=FIFF.FIFFV_COORD_MRI,
    )
    record = SimpleNamespace(load_file=lambda: {"surfs": [surface]})
    figure = analysis_images._render_bem(record, fs_subject)
    path = tmp_path / "bem.png"
    analysis_images._save_png(figure, path)
    assert any(axis.collections for axis in figure.axes)
    assert path.read_bytes().startswith(b"\x89PNG")
    assert not (fs_subject / "bem").exists()


def test_bids_t1_landmarks_convert_to_freesurfer_surface_ras(tmp_path):
    from mne._fiff.constants import FIFF

    fs_subject = tmp_path / "subjects" / "sub-01"
    (fs_subject / "mri").mkdir(parents=True)
    image = np.zeros((16, 16, 16), dtype=np.float32)
    fs_t1 = nib.MGHImage(image, np.eye(4))
    nib.save(fs_t1, fs_subject / "mri" / "T1.mgz")
    affine = np.eye(4)
    affine[:3, 3] = [1, 2, 3]
    mri = tmp_path / "sub-01_T1w.nii.gz"
    nib.save(nib.Nifti1Image(image, affine), mri)
    positions = {"LPA": [1, 2, 3], "NAS": [4, 5, 6], "RPA": [7, 8, 9]}
    mri.with_name("sub-01_T1w.json").write_text(
        json.dumps({"AnatomicalLandmarkCoordinates": positions})
    )

    fiducials = tmp_path / "mri-fiducials.fif"
    analysis_images._write_mri_fiducials(mri, fs_subject, fiducials)
    points, frame = mne.io.read_fiducials(fiducials)
    assert frame == FIFF.FIFFV_COORD_MRI
    saved = {point["ident"]: point["r"] for point in points}
    for ident, key in ((FIFF.FIFFV_POINT_LPA, "LPA"),
                       (FIFF.FIFFV_POINT_NASION, "NAS"),
                       (FIFF.FIFFV_POINT_RPA, "RPA")):
        x, y, z = np.asarray(positions[key]) + affine[:3, 3]
        expected = np.array([8 - x, z - 8, 8 - y]) / 1000
        np.testing.assert_allclose(saved[ident], expected)


def test_missing_atlas_still_renders_both_inflated_hemispheres(tmp_path, monkeypatch):
    matplotlib.use("Agg")
    seen = {}

    class FakeBrain:
        def __init__(self, subject, **kwargs):
            seen.update(subject=subject, **kwargs)

        def screenshot(self):
            return np.zeros((20, 20, 3))

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(mne.viz, "Brain", FakeBrain)
    spec = SimpleNamespace(static_values={"parcellation": "unavailable"})
    figure = analysis_images._render_brain(spec, tmp_path / "sub-01")
    assert seen["hemi"] == "split"
    assert seen["views"] == ["lateral", "medial"]
    assert seen["surf"] == "inflated"
    assert seen["closed"]
    assert figure.axes[0].get_title() == "Inflated cortex"


def test_independent_images_continue_after_prerequisite_failure(
    tmp_path, analysis, monkeypatch, capsys,
):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec, _, dataset = analysis
    raw = mne.io.RawArray(np.ones((1, 10)), mne.create_info(["MEG1"], 160, "mag"))

    def load_raw(record, **kwargs):
        assert record.key == "raw"
        assert kwargs["extra_params"]["system_clock"] == "ignore"
        return raw

    def fail_bem(*_):
        raise ValueError("missing BEM mesh")

    monkeypatch.setattr(ArtifactRecord, "load_file", load_raw)
    monkeypatch.setattr(analysis_images, "_render_bem", fail_bem)
    for name in ("_render_coreg", "_render_brain", "_render_psd"):
        monkeypatch.setattr(analysis_images, name, lambda *_: plt.figure())
    count = analysis_images.render_images(spec, dataset, tmp_path / "subjects")

    assert count == 3
    output = capsys.readouterr()
    assert "QA FAILED: BEM: missing BEM mesh" in output.err
    assert "QA RESULT: 3/4 images created" in output.out
    root = Path(tmp_path / "bids/derivatives/QAStudy/QAfiles")
    assert len(list(root.rglob("*.png"))) == 3
