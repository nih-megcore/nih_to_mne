"""Render analysis QA images for one BIDS MEG run under xvfb-run."""

from __future__ import annotations

import argparse
from functools import cache
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from mne_bids import get_bids_path_from_fname
import numpy as np

from nih2mne.bids_templates import FilterSpec, MEGDerivativeTemplate, _project_name
from nih2mne.proc.derivative_review import analyze_processing_script
from nih2mne.proc.megcore_utils import git_blob_hash, provenance_sidecar_path


QA_IMAGE_DESCRIPTIONS = {
    "BEM": "qaBem",
    "Coregistration": "qaCoreg",
    "Inflated brain": "qaParc",
    "PSD": "qaPsd",
}


def qa_output_root(bids_root, project):
    """Return the QA folder for one derivative project."""
    return Path(bids_root) / "derivatives" / _project_name(project) / "QAfiles"


def load_qa_script(script, expected_hash=None):
    """Read the script settings and verify the content used to obtain them."""
    script_hash = git_blob_hash(script)
    if expected_hash is not None and script_hash != expected_hash:
        raise ValueError(f"The processing script changed after selection: {script}")
    spec = analyze_processing_script(script)
    if git_blob_hash(script) != script_hash:
        raise ValueError(f"The processing script changed while being read: {script}")
    FilterSpec(**dict(spec.filter_kwargs))
    return spec, script_hash


def build_qa_command(script, script_hash, dataset, subjects_dir, mri=None):
    """Build the same rendering command for Swarm, Slurm, and local execution."""
    command = [
        "xvfb-run", "-a", "-s", "-screen 0 1280x1024x24", "-e", "/dev/stderr",
        sys.executable, "-m", __name__,
        "--processing-script", str(Path(script).absolute()),
        "--script-hash", script_hash,
        "--meg", str(Path(dataset).absolute()),
        "--subjects-dir", str(Path(subjects_dir).absolute()),
    ]
    if mri:
        command.extend(("--mri", str(Path(mri).absolute())))
    return command


def qa_image_paths(template):
    """Name images using the same run entities and filter label as derivatives."""
    root = qa_output_root(template.bids_root, template.project)
    base = template.primary.copy().update(
        root=root, datatype="meg", suffix="meg", extension=".png",
        processing=template.filter_spec.processing_label, check=False,
    )
    paths = {}
    for name, description in QA_IMAGE_DESCRIPTIONS.items():
        bids_path = base.copy().update(description=description)
        paths[name] = bids_path.directory / bids_path.basename
    return paths


def _resolve_artifact(spec, template, key):
    candidates = [template.artifact(key, **item.kwargs)
                  for item in spec.outputs if item.key == key]
    if not candidates:
        return template.artifact(key)
    if len({item.path for item in candidates}) > 1:
        paths = "\n".join(str(item.path) for item in candidates)
        raise ValueError(f"The script declares more than one {key} path:\n{paths}")
    return candidates[0]


def _provenance_input(record, bids_root, key):
    path = provenance_sidecar_path(record)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = payload.get("NIH2MNEProvenance", {}).get("Inputs", {}).get(key)
    if value is None:
        return None
    prefix = "{bids_root}/"
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ValueError(f"Invalid {key} path in {path}")
    relative = Path(value.removeprefix(prefix))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid {key} path in {path}")
    return bids_root / relative


def _render_bem(record, fs_subject):
    import mne
    from mne._fiff.constants import FIFF

    surfaces = record.load_file()["surfs"]
    surface_names = {
        FIFF.FIFFV_BEM_SURF_ID_BRAIN: "inner_skull",
        FIFF.FIFFV_BEM_SURF_ID_SKULL: "outer_skull",
        FIFF.FIFFV_BEM_SURF_ID_HEAD: "outer_skin",
    }
    # plot_bem reads named FreeSurfer surface files. Stage the actual solution
    # surfaces so the image reflects the model this analysis used.
    with tempfile.TemporaryDirectory() as scratch:
        subject = Path(scratch) / fs_subject.name
        bem_dir = subject / "bem"
        bem_dir.mkdir(parents=True)
        (subject / "surf").symlink_to(fs_subject / "surf", target_is_directory=True)
        for surface in surfaces:
            if surface["coord_frame"] != FIFF.FIFFV_COORD_MRI:
                raise ValueError(f"BEM surface is outside MRI coordinates: {record.path}")
            name = surface_names[surface["id"]]
            mne.write_surface(bem_dir / f"{name}.surf", surface["rr"] * 1000, surface["tris"])
        has_white = all((fs_subject / "surf" / f"{hemi}.white").is_file()
                        for hemi in ("lh", "rh"))
        return mne.viz.plot_bem(
            fs_subject.name, subjects_dir=scratch,
            mri=str(fs_subject / "mri" / "T1.mgz"),
            brain_surfaces="white" if has_white else None,
            orientation="coronal", show=False,
        )


def _write_mri_fiducials(mri, fs_subject, filename):
    import mne
    import nibabel as nib

    name = mri.name.removesuffix(".gz").removesuffix(".nii")
    sidecar = mri.with_name(f"{name}.json")
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    coords = {
        key.upper(): value for key, value in data["AnatomicalLandmarkCoordinates"].items()
    }
    nasion = coords.get("NAS", coords.get("NASION"))
    voxels = np.asarray([coords.get("LPA"), nasion, coords.get("RPA")], dtype=float)
    if voxels.shape != (3, 3) or not np.isfinite(voxels).all():
        raise ValueError(f"Incomplete anatomical landmarks in {sidecar}")
    fs_header = nib.load(fs_subject / "mri" / "T1.mgz").header
    # BIDS T1 voxel -> scanner RAS -> FreeSurfer surface RAS (meters).
    transform = fs_header.get_vox2ras_tkr() @ fs_header.get_ras2vox() @ nib.load(mri).affine
    lpa, nasion, rpa = nib.affines.apply_affine(transform, voxels) / 1000
    points = mne.channels.make_dig_montage(
        lpa=lpa, nasion=nasion, rpa=rpa, coord_frame="mri",
    )
    mne.io.write_fiducials(filename, points.dig, coord_frame="mri")


def _mri_fiducials(record, template, selected_mri, fs_subject, scratch):
    recorded_mri = _provenance_input(record, template.bids_root, "t1w")
    errors = []
    for mri in dict.fromkeys((recorded_mri, selected_mri)):
        if mri is None:
            continue
        try:
            anat = get_bids_path_from_fname(mri, check=False)
            if anat.subject != template.primary.subject or anat.suffix != "T1w":
                raise ValueError("expected a same-subject BIDS T1w")
            fid_path = Path(scratch) / "mri-fiducials.fif"
            _write_mri_fiducials(mri, fs_subject, fid_path)
            return fid_path, mri.name
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as error:
            errors.append(f"{mri}: {error}")
    fs_fids = fs_subject / "bem" / f"{fs_subject.name}-fiducials.fif"
    if fs_fids.is_file():
        return fs_fids, fs_fids.name
    raise ValueError("\n".join([f"Missing measured MRI fiducials: {fs_fids}", *errors]))


def _meg_picks(raw):
    import mne

    picks = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude="bads")
    if not picks.size:
        raise ValueError("No usable MEG sensors in the recording")
    return picks


def _render_coreg(raw, record, template, fs_subject, selected_mri):
    import matplotlib.pyplot as plt
    import mne

    _meg_picks(raw)
    montage = raw.get_montage()
    positions = montage.get_positions() if montage is not None else {}
    for key in ("lpa", "nasion", "rpa"):
        point = positions.get(key)
        if point is None or not np.isfinite(point).all():
            raise ValueError(f"Missing MEG fiducial: {key}")
    trans = record.load_file()
    with tempfile.TemporaryDirectory() as scratch:
        fid_path, fid_source = _mri_fiducials(record, template, selected_mri, fs_subject, scratch)
        scene = mne.viz.create_3d_figure(size=(800, 800), bgcolor=(0.5, 0.5, 0.5))
        try:
            mne.viz.plot_alignment(
                raw.info, trans=trans, subject=fs_subject.name,
                subjects_dir=fs_subject.parent, surfaces={"head": 0.35},
                coord_frame="mri", meg=["sensors"], eeg=False, ecog=False,
                seeg=False, fnirs=False, dbs=False, dig="fiducials",
                mri_fiducials=fid_path, fig=scene,
            )
            views = ("Anterior", "Left lateral", "Right lateral")
            images = []
            for azimuth in (90, 0, 180):
                mne.viz.set_3d_view(
                    scene, azimuth=azimuth, elevation=90, focalpoint="auto", distance="auto",
                )
                images.append(scene.plotter.screenshot())
        finally:
            mne.viz.close_3d_figure(scene)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    for axis, title, image in zip(axes, views, images):
        axis.imshow(image)
        axis.set_title(title)
        axis.set_axis_off()
    figure.suptitle(f"MRI–MEG coregistration  |  MRI fiducials: {fid_source}")
    return figure


def _atlas_name(spec, fs_subject):
    value = spec.static_values.get("parcellation", spec.static_values.get("parc", "aparc"))
    if value is None or value is False or value == "":
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError(f"Expected a FreeSurfer atlas name, got {value!r}")
    if all((fs_subject / "label" / f"{hemi}.{value}.annot").is_file()
           for hemi in ("lh", "rh")):
        return value
    print(f"QA INFO: Atlas {value} is unavailable, showing the unannotated brain", flush=True)
    return None


def _render_brain(spec, fs_subject):
    import matplotlib.pyplot as plt
    import mne

    atlas = _atlas_name(spec, fs_subject)
    brain = mne.viz.Brain(
        fs_subject.name, hemi="split", surf="inflated", subjects_dir=fs_subject.parent,
        views=["lateral", "medial"], cortex="low_contrast", background="white",
        size=(1200, 800),
    )
    try:
        if atlas is not None:
            brain.add_annotation(atlas)
        image = brain.screenshot()
    finally:
        brain.close()
    figure, axis = plt.subplots(figsize=(10, 7), layout="constrained")
    axis.imshow(image)
    axis.set_axis_off()
    axis.set_title(f"Inflated cortex ({atlas})" if atlas else "Inflated cortex")
    return figure


def _last_meg_sample(raw, picks, block_size=8192):
    """Locate the last nonzero sample without reading the full recording."""
    for stop in range(raw.n_times, 0, -block_size):
        start = max(0, stop - block_size)
        data = raw.get_data(picks=picks, start=start, stop=stop)
        nonzero = np.flatnonzero(np.any(data != 0, axis=0))
        if nonzero.size:
            return start + int(nonzero[-1])
    raise ValueError("All selected MEG samples are zero")


def _render_psd(raw):
    picks = _meg_picks(raw)
    last_sample = _last_meg_sample(raw, picks)
    if last_sample == 0:
        raise ValueError("Only one usable MEG sample remains after cropping")
    sfreq = raw.info["sfreq"]
    cropped = raw.n_times - last_sample - 1
    if cropped:
        raw = raw.copy().crop(tmin=0, tmax=last_sample / sfreq)
    spectrum = raw.compute_psd(
        method="welch", picks=picks, fmin=0, fmax=min(100, sfreq / 2),
        n_fft=min(raw.n_times, 2048),
    )
    figure = spectrum.plot(spatial_colors=False, show=False)
    figure.suptitle(
        f"Raw MEG sensor PSD ({cropped:,} trailing zero samples removed)"
        if cropped else "Raw MEG sensor PSD"
    )
    return figure


def _save_png(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        figure.savefig(staged, dpi=180, bbox_inches="tight")
        staged.replace(path)


def render_images(spec, dataset, subjects_dir, selected_mri=None):
    """Write all available images and return the count that succeeded."""
    import matplotlib.pyplot as plt

    dataset = Path(dataset).absolute()
    primary = get_bids_path_from_fname(dataset, check=False)
    template = MEGDerivativeTemplate(
        primary, project=spec.project, filter_spec=FilterSpec(**dict(spec.filter_kwargs)),
        space=spec.space,
    )
    fs_subject = Path(subjects_dir).absolute() / f"sub-{primary.subject}"
    selected_mri = Path(selected_mri).absolute() if selected_mri is not None else None

    @cache
    def raw():
        options = {"system_clock": "ignore", "clean_names": True} if dataset.suffix == ".ds" else {}
        return template.artifact("raw").load_file(extra_params=options)

    def bem():
        record = _resolve_artifact(spec, template, "bem")
        anatomy = _provenance_input(record, template.bids_root, "freesurfer_subject")
        return _render_bem(record, anatomy or fs_subject)

    renderers = {
        "BEM": bem,
        "Coregistration": lambda: _render_coreg(
            raw(), _resolve_artifact(spec, template, "trans"), template, fs_subject, selected_mri,
        ),
        "Inflated brain": lambda: _render_brain(spec, fs_subject),
        "PSD": lambda: _render_psd(raw()),
    }
    paths = qa_image_paths(template)
    successes = 0
    for name, render in renderers.items():
        try:
            _save_png(render(), paths[name])
        except Exception as error:
            print(f"QA FAILED: {name}: {error}", file=sys.stderr, flush=True)
        else:
            successes += 1
            print(f"QA CREATED: {paths[name]}", flush=True)
        finally:
            plt.close("all")
    if raw.cache_info().currsize:
        raw().close()
    print(f"QA RESULT: {successes}/{len(paths)} images created for {dataset.name}", flush=True)
    return successes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processing-script", type=Path, required=True)
    parser.add_argument("--script-hash", required=True)
    parser.add_argument("--meg", type=Path, required=True)
    parser.add_argument("--subjects-dir", type=Path, required=True)
    parser.add_argument("--mri", type=Path)
    args = parser.parse_args(argv)
    if not os.environ.get("DISPLAY"):
        parser.error("Run image generation with xvfb-run")
    try:
        spec, _ = load_qa_script(args.processing_script, args.script_hash)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    os.environ["QT_QPA_PLATFORM"] = "xcb"
    import matplotlib

    matplotlib.use("Agg")
    import mne
    from nih2mne.GUI.qt_compat import QtWidgets

    try:
        # MNE checks the X connection before constructing its Qt application.
        mne.viz.set_3d_backend("pyvistaqt")
        probe = mne.viz.create_3d_figure(size=(100, 100))
        app = QtWidgets.QApplication.instance()
        mne.viz.close_3d_figure(probe)
    except (ImportError, OSError, RuntimeError) as error:
        parser.error(f"Cannot initialize the Xvfb 3D renderer: {error}")

    try:
        count = render_images(spec, args.meg, args.subjects_dir, args.mri)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if app is not None:
        app.processEvents()
    return int(count != len(QA_IMAGE_DESCRIPTIONS))


if __name__ == "__main__":
    sys.exit(main())
