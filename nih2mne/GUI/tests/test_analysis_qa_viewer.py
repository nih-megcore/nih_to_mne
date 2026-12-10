"""Offscreen tests for the Qt QA viewer and background saves."""

import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from nih2mne.GUI import analysis_qa_viewer as viewer_module
from nih2mne.GUI.qt_compat import QtGui, QtTest, QtWidgets
from nih2mne.dataQA.analysis_images import QA_IMAGE_DESCRIPTIONS, qa_output_root
from nih2mne.dataQA.analysis_review import iter_qa_images, read_qa_status


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _image(qa_root, subject, *, variant="filt1to40", description="qaBem", readable=True):
    folder = qa_root / f"sub-{subject}/meg"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"sub-{subject}_task-rest_run-01_proc-{variant}_desc-{description}_meg.png"
    if readable:
        thumbnail = QtGui.QImage(80, 60, QtGui.QImage.Format.Format_RGB32)
        thumbnail.fill(QtGui.QColor("navy"))
        assert thumbnail.save(str(path))
    else:
        path.write_bytes(b"not a PNG")
    return path


def _wait_for(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QtTest.QTest.qWait(10)
    assert predicate()


@pytest.mark.parametrize("label, description", QA_IMAGE_DESCRIPTIONS.items())
def test_project_selection_offers_all_generated_types(qapp, tmp_path, label, description):
    root = qa_output_root(tmp_path, "Study")
    images = {_image(root, "01", description=description),
              _image(root, "01", variant="filt1to60", description=description)}
    dialog = viewer_module.QAImageSelectionDialog(tmp_path, str(tmp_path))
    assert dialog.source.currentText() == "Derivative project"
    assert dialog.project.currentText() == "Study"
    assert not dialog.open_button.isEnabled()
    dialog.qa_type.setCurrentText(label)
    dialog.open_button.click()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert {image.path for image in dialog.images} == images


def test_processing_script_selects_project_and_variant(qapp, tmp_path, monkeypatch):
    root = qa_output_root(tmp_path, "Study")
    matching = _image(root, "01")
    _image(root, "01", variant="filt1to60")
    _image(qa_output_root(tmp_path, "Other"), "02")
    script = tmp_path / "processing.py"
    script.write_text(
        'recipe = FilterSpec(l_freq=1, h_freq=40)\n'
        'template = MEGDerivativeTemplate(primary, project="Study", filter_spec=recipe)\n'
        'artifacts = template.evaluate()\n'
        'load_or_make(artifacts["bem"], build_bem, save_bem, logger)\n'
        'raise AssertionError("The processing script must never run")\n', encoding="utf-8",
    )
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (str(script), ""))
    notices = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *args: notices.append(args[2]))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: pytest.fail(args[2]))

    dialog = viewer_module.QAImageSelectionDialog(tmp_path, str(tmp_path))
    dialog.source.setCurrentText("Processing script")
    dialog._choose_script()
    dialog.qa_type.setCurrentText("PSD")
    dialog.open_button.click()
    assert "No PSD images for processing variant filt1to40" in notices[0]
    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted
    dialog.qa_type.setCurrentText("BEM")
    dialog.open_button.click()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert [image.path for image in dialog.images] == [matching]


def test_image_grows_and_shrinks_with_viewer(qapp, tmp_path):
    root = qa_output_root(tmp_path, "Study")
    _image(root, "01")
    images = list(iter_qa_images(root))
    dialog = viewer_module.QAImageViewer(root, "BEM", images, viewer_module.QAStatusWriter())
    dialog.show()
    tile = dialog.tiles[images[0].key]

    def image_size(window_width, window_height):
        dialog.resize(window_width, window_height)
        qapp.processEvents()
        pixels = tile.grab().toImage()
        navy = QtGui.QColor("navy")
        mid_x, mid_y = pixels.width() // 2, pixels.height() // 2
        width = sum(pixels.pixelColor(x, mid_y) == navy for x in range(pixels.width()))
        height = sum(pixels.pixelColor(mid_x, y) == navy for y in range(pixels.height()))
        return width, height

    small = image_size(750, 480)
    large = image_size(1200, 760)
    assert large[0] > small[0] > 0
    assert large[1] > small[1] > 0
    assert large[0] / large[1] == pytest.approx(80 / 60, rel=0.02)
    assert image_size(750, 480) == small
    dialog.close()


def test_tile_cycle_reopens_and_saves_after_close(qapp, tmp_path, monkeypatch):
    root = qa_output_root(tmp_path, "Study")
    for index in range(1, 8):
        _image(root, f"{index:02d}", readable=index != 7)
    images = sorted(iter_qa_images(root), key=lambda image: image.key)
    writer = viewer_module.QAStatusWriter()
    started, release = threading.Event(), threading.Event()
    actual_save = viewer_module.save_qa_status
    finished = []
    writer.finished.connect(lambda _path, key, status, error: finished.append((key, status, error)))

    def slow_save(*args):
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("test did not release the writer")
        actual_save(*args)

    monkeypatch.setattr(viewer_module, "save_qa_status", slow_save)
    dialog = viewer_module.QAImageViewer(root, "BEM", images, writer)
    dialog.show()
    key, other = images[0].key, images[1].key
    try:
        assert len(dialog.tiles) == 6
        assert dialog.tiles[key].text().endswith("Neutral")
        dialog.tiles[key].click()
        assert started.wait(timeout=5)
        assert dialog.tiles[key].text().endswith("Good")
        dialog.tiles[key].click()
        assert dialog.tiles[key].text().endswith("Bad")
        dialog.tiles[key].click()
        assert dialog.tiles[key].text().endswith("Neutral")
        dialog.tiles[other].click()
        assert dialog.save_notice.text() == "Saving 4 rating(s)…"
        dialog.next.click()
        assert dialog.page_label.text() == "Page 2 of 2"
        assert not dialog.next.isEnabled()
        assert not dialog.tiles[images[6].key].isEnabled()
        dialog.previous.click()
        assert dialog.page_label.text() == "Page 1 of 2"
        dialog.close()
        assert not dialog.isVisible()
        assert not dialog.log_path.exists()

        reopened = viewer_module.QAImageViewer(root, "BEM", images, writer)
        assert reopened.tiles[other].text().endswith("Good")
    finally:
        release.set()
        _wait_for(lambda: not writer.pending_count(dialog.log_path))

    assert finished == [(key, "Good", None), (key, "Bad", None), (key, "Neutral", None),
                        (other, "Good", None)]
    stored = read_qa_status(dialog.log_path)
    assert stored[key[0]][key[1]][key[2]][key[3]] == "Neutral"
    assert stored[other[0]][other[1]][other[2]][other[3]] == "Good"
    restored = viewer_module.QAImageViewer(root, "BEM", images, writer)
    assert restored.tiles[key].text().endswith("Neutral")
    assert restored.tiles[other].text().endswith("Good")


def test_failed_save_shows_the_log_path(qapp, tmp_path):
    root = qa_output_root(tmp_path, "Study")
    _image(root, "01")
    images = list(iter_qa_images(root))
    writer = viewer_module.QAStatusWriter()
    dialog = viewer_module.QAImageViewer(root, "BEM", images, writer)
    dialog.log_path.write_text("sub-01: [", encoding="utf-8")
    dialog.tiles[images[0].key].click()
    _wait_for(lambda: not writer.pending_count(dialog.log_path))
    assert "Could not save" in dialog.save_notice.text()
    assert str(dialog.log_path) in dialog.save_notice.text()
    assert dialog.log_path.read_text(encoding="utf-8") == "sub-01: ["
