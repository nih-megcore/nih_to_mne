"""Regression tests for the QA image inventory and rating log."""

import multiprocessing

from mne_bids import BIDSPath
import pytest

from nih2mne.bids_templates import FilterSpec, MEGDerivativeTemplate
from nih2mne.dataQA.analysis_images import qa_image_paths, qa_output_root
from nih2mne.dataQA.analysis_review import iter_qa_images, qa_projects, read_qa_status, save_qa_status


def test_find_generated_images_and_keep_distinct_bids_runs(tmp_path):
    primary = BIDSPath(root=tmp_path, datatype="meg", suffix="meg", extension=".ds",
                       subject="01", task="rest")
    root = qa_output_root(tmp_path, "Study")
    keys = set()
    for session, run, h_freq in ((None, None, 40), ("02", "03", 40), ("02", "03", 60)):
        dataset = primary.copy().update(session=session, run=run)
        recipe = FilterSpec(l_freq=1, h_freq=h_freq)
        template = MEGDerivativeTemplate(dataset, project="Study", filter_spec=recipe)
        for path in qa_image_paths(template).values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            keys.add(path)
    (root / "sub-01/meg/sub-01_task-rest_desc-other_meg.png").touch()
    (root / "sub-01/meg/sub-02_task-rest_desc-qaBem_meg.png").touch()
    qa_output_root(tmp_path, "Empty").mkdir(parents=True)

    assert qa_projects(tmp_path) == ["Study"]
    assert {image.path for image in iter_qa_images(root)} == keys
    assert {image.key for image in iter_qa_images(root, description="qaBem")} == {
        ("sub-01", "task-rest", "run-none_proc-filt1to40", "qaBem"),
        ("sub-01", "task-rest", "ses-02_run-03_proc-filt1to40", "qaBem"),
        ("sub-01", "task-rest", "ses-02_run-03_proc-filt1to60", "qaBem"),
    }
    assert len(list(iter_qa_images(root, description="qaBem", processing="filt1to40"))) == 2


def test_rating_keys_distinguish_acquisition_recording_and_type(tmp_path):
    folder = tmp_path / "sub-01/ses-01/meg"
    folder.mkdir(parents=True)
    expected = {}
    for acquisition, recording, kind, rating in (("a", "main", "qaBem", "Good"),
                                                  ("a", "backup", "qaBem", "Bad"),
                                                  ("b", "main", "qaBem", "Neutral"),
                                                  ("a", "main", "qaPsd", "Bad")):
        identity = f"ses-01_acq-{acquisition}_run-02_proc-filt_recording-{recording}"
        filename = identity.replace("_acq-", "_task-rest_acq-")
        path = folder / f"sub-01_{filename}_desc-{kind}_meg.png"
        path.touch()
        expected[path] = (("sub-01", "task-rest", identity, kind), rating)

    log = tmp_path / "qa_status.yaml"
    for image in iter_qa_images(tmp_path):
        key, rating = expected[image.path]
        assert image.key == key
        save_qa_status(log, key, rating)
    ratings = read_qa_status(log)
    for (subject, task, run, kind), rating in expected.values():
        assert ratings[subject][task][run][kind] == rating


def _write_concurrent_ratings(path, subject, barrier):
    barrier.wait(timeout=15)
    for index in range(8):
        save_qa_status(path, (subject, "task-rest", f"run-{index:02d}", "qaPsd"), "Good")


def test_concurrent_processes_merge_ratings(tmp_path):
    path = tmp_path / "qa_status.yaml"
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    subjects = ("sub-01", "sub-02")
    processes = [context.Process(target=_write_concurrent_ratings, args=(path, subject, barrier))
                 for subject in subjects]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=20)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
    ratings = read_qa_status(path)
    assert set(ratings) == set(subjects)
    for subject in subjects:
        assert ratings[subject]["task-rest"] == {
            f"run-{index:02d}": {"qaPsd": "Good"} for index in range(8)
        }


@pytest.mark.parametrize("invalid", ["sub-01: [", "sub-01: Good", "- Bad"])
def test_invalid_yaml_is_reported_and_preserved(tmp_path, invalid):
    path = tmp_path / "qa_status.yaml"
    path.write_text(invalid, encoding="utf-8")
    key = ("sub-01", "task-rest", "run-none_proc-filt", "qaBem")
    with pytest.raises(ValueError, match="Invalid QA ratings"):
        save_qa_status(path, key, "Good")
    assert path.read_text(encoding="utf-8") == invalid
