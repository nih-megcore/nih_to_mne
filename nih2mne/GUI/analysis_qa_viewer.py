"""Qt selector and tiled reviewer for generated analysis QA images."""

import logging
import math

from nih2mne.bids_templates import FilterSpec
from nih2mne.dataQA.analysis_images import QA_IMAGE_DESCRIPTIONS, load_qa_script, qa_output_root
from nih2mne.dataQA.analysis_review import (
    QA_STATUS_FILENAME,
    QA_STATUSES,
    iter_qa_images,
    qa_projects,
    read_qa_status,
    save_qa_status,
)
from nih2mne.GUI.qt_compat import QtCore, QtGui, QtWidgets


_STATUS_COLORS = {"Neutral": "#777777", "Good": "#248347", "Bad": "#bd3935"}
_NEXT_STATUS = dict(zip(QA_STATUSES, (*QA_STATUSES[1:], QA_STATUSES[0])))
_TILE_BORDER = 4.5
_TILE_PADDING = 5


class QAImageSelectionDialog(QtWidgets.QDialog):
    """Select a project or script and one of the generator's QA types."""

    def __init__(self, bids_root, script_dir, parent=None):
        super().__init__(parent)
        self.bids_root = bids_root
        self.script_dir = script_dir
        self.setWindowTitle("Open QA Images")
        layout = QtWidgets.QFormLayout(self)

        self.source = QtWidgets.QComboBox()
        self.source.addItems(("Derivative project", "Processing script"))
        layout.addRow("Select by", self.source)

        self.project = QtWidgets.QComboBox()
        self.project.addItems(qa_projects(bids_root))
        self.project.setPlaceholderText("No projects with generated QA images")
        if self.project.count():
            self.project.setCurrentIndex(0)

        self.script = QtWidgets.QLineEdit()
        self.script.setReadOnly(True)
        self.script.setPlaceholderText("Select a processing script")
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self._choose_script)
        script_picker = QtWidgets.QWidget()
        script_layout = QtWidgets.QHBoxLayout(script_picker)
        script_layout.setContentsMargins(0, 0, 0, 0)
        script_layout.addWidget(self.script)
        script_layout.addWidget(browse)

        self.source_fields = QtWidgets.QStackedWidget()
        self.source_fields.addWidget(self.project)
        self.source_fields.addWidget(script_picker)
        layout.addRow(self.source_fields)

        self.qa_type = QtWidgets.QComboBox()
        self.qa_type.setPlaceholderText("Select a QA type")
        for label, description in QA_IMAGE_DESCRIPTIONS.items():
            self.qa_type.addItem(label, description)
        layout.addRow("QA type", self.qa_type)

        standard = QtWidgets.QDialogButtonBox.StandardButton
        buttons = QtWidgets.QDialogButtonBox(standard.Open | standard.Cancel)
        self.open_button = buttons.button(standard.Open)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

        self.source.currentIndexChanged.connect(self.source_fields.setCurrentIndex)
        self.source.currentIndexChanged.connect(self._update_open_button)
        self.project.currentIndexChanged.connect(self._update_open_button)
        self.script.textChanged.connect(self._update_open_button)
        self.qa_type.currentIndexChanged.connect(self._update_open_button)
        if not self.project.count():
            self.source.setCurrentIndex(1)
        self._update_open_button()

    def _choose_script(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Processing Script", self.script_dir, "Python scripts (*.py)",
        )
        if path:
            self.script.setText(path)

    def _update_open_button(self):
        chosen_source = (self.script.text() if self.source.currentIndex()
                         else self.project.currentText())
        self.open_button.setEnabled(bool(chosen_source) and self.qa_type.currentIndex() >= 0)

    def accept(self):
        if not self.open_button.isEnabled():
            return
        qa_name, description = self.qa_type.currentText(), self.qa_type.currentData()
        try:
            project, processing = self.project.currentText(), None
            if self.source.currentIndex():
                spec, _ = load_qa_script(self.script.text())
                project = spec.project
                processing = FilterSpec(**dict(spec.filter_kwargs)).processing_label
            qa_root = qa_output_root(self.bids_root, project)
            images = sorted(iter_qa_images(qa_root, description=description, processing=processing),
                            key=lambda image: image.key)
        except (OSError, ValueError, TypeError) as error:
            QtWidgets.QMessageBox.warning(self, "Cannot Open QA Images", str(error))
            return
        if not images:
            filter_text = f" for processing variant {processing}" if processing else ""
            QtWidgets.QMessageBox.information(
                self, "No QA Images", f"No {qa_name} images{filter_text} were found in\n{qa_root}",
            )
            return
        self.qa_root, self.qa_name, self.images = qa_root, qa_name, images
        super().accept()


class _SaveRating(QtCore.QRunnable):
    def __init__(self, path, key, status, completed):
        super().__init__()
        self.path, self.key, self.status = path, key, status
        self.completed = completed

    def run(self):
        error = None
        try:
            save_qa_status(self.path, self.key, self.status)
        except Exception as failure:
            error = str(failure)
            logging.getLogger(__name__).error("Cannot save QA rating to %s: %s", self.path, error)
        self.completed.emit(self.path, self.key, self.status, error)


class QAStatusWriter(QtCore.QObject):
    """Serialize rating writes off the GUI thread for the life of the app."""

    finished = QtCore.pyqtSignal(object, object, str, object)
    _completed = QtCore.pyqtSignal(object, object, str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pool = QtCore.QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._pending = {}
        self._completed.connect(self._on_completed, QtCore.Qt.ConnectionType.QueuedConnection)

    @classmethod
    def for_application(cls):
        app = QtWidgets.QApplication.instance()
        writer = app.findChild(cls)
        if writer is None:
            writer = cls(app)
            # The review window can close immediately. Drain queued writes if
            # the entire application exits before the worker finishes.
            app.aboutToQuit.connect(writer._pool.waitForDone)
        return writer

    def submit(self, path, key, status):
        count, _ = self._pending.get((path, key), (0, None))
        self._pending[path, key] = count + 1, status
        self._pool.start(_SaveRating(path, key, status, self._completed))

    def pending_status(self, path, key):
        return self._pending.get((path, key), (0, None))[1]

    def pending_count(self, path):
        return sum(count for (log, _), (count, _) in self._pending.items() if log == path)

    def _on_completed(self, path, key, status, error):
        count, latest = self._pending[path, key]
        if count == 1:
            del self._pending[path, key]
        else:
            self._pending[path, key] = count - 1, latest
        self.finished.emit(path, key, status, error)


class _QAImageTile(QtWidgets.QToolButton):
    """Fit the full-resolution QA image above the rating caption."""

    def __init__(self, path):
        super().__init__()
        reader = QtGui.QImageReader(str(path))
        self._image = QtGui.QPixmap.fromImage(reader.read())
        self.setEnabled(not self._image.isNull())
        self.setToolTip(str(path) if self.isEnabled() else
                        f"Cannot read {path}\n{reader.errorString()}")
        self.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        policy = QtWidgets.QSizePolicy.Policy
        self.setSizePolicy(policy.Expanding, policy.Expanding)

    def paintEvent(self, event):
        if self._image.isNull():
            super().paintEvent(event)
            return

        # Keep the native button frame and draw the image and caption inside it.
        option = QtWidgets.QStyleOptionToolButton()
        self.initStyleOption(option)
        option.text = ""
        painter = QtWidgets.QStylePainter(self)
        painter.drawComplexControl(QtWidgets.QStyle.ComplexControl.CC_ToolButton, option)

        inset = math.ceil(_TILE_BORDER) + _TILE_PADDING
        content = self.rect().adjusted(inset, inset, -inset, -inset)
        alignment = QtCore.Qt.AlignmentFlag
        caption_alignment = alignment.AlignHCenter | alignment.AlignBottom
        caption = painter.boundingRect(content, caption_alignment, self.text())
        painter.drawItemText(content, caption_alignment, option.palette, self.isEnabled(),
                             self.text(), QtGui.QPalette.ColorRole.ButtonText)

        content.setBottom(caption.top() - _TILE_PADDING - 1)
        if not content.isEmpty():
            size = self._image.size().scaled(content.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)
            target = QtCore.QRect(QtCore.QPoint(), size)
            target.moveCenter(content.center())
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(target, self._image)


class QAImageViewer(QtWidgets.QDialog):
    """Review a single QA type in pages of six clickable image tiles."""

    columns = 3
    page_size = 6

    def __init__(self, qa_root, qa_name, images, writer, parent=None):
        super().__init__(parent)
        self.log_path = (qa_root / QA_STATUS_FILENAME).resolve()
        self.writer = writer
        self.images = images
        self.page = 0
        self.page_count = (len(images) + self.page_size - 1) // self.page_size
        self.tiles = {}
        self._save_errors = {}
        saved = read_qa_status(self.log_path)
        self.ratings = {}
        for image in images:
            subject, task, run, kind = image.key
            rating = saved.get(subject, {}).get(task, {}).get(run, {}).get(kind, "Neutral")
            self.ratings[image.key] = writer.pending_status(self.log_path, image.key) or rating

        self.setWindowTitle(f"Review QA Imgs — {qa_root.parent.name} — {qa_name}")
        layout = QtWidgets.QVBoxLayout(self)
        self.grid = QtWidgets.QGridLayout()
        for column in range(self.columns):
            self.grid.setColumnStretch(column, 1)
        for row in range(self.page_size // self.columns):
            self.grid.setRowStretch(row, 1)
        layout.addLayout(self.grid, 1)

        navigation = QtWidgets.QHBoxLayout()
        self.previous = QtWidgets.QPushButton("Previous")
        self.next = QtWidgets.QPushButton("Next")
        self.page_label = QtWidgets.QLabel()
        self.previous.clicked.connect(lambda: self._show_page(self.page - 1))
        self.next.clicked.connect(lambda: self._show_page(self.page + 1))
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        for widget in (self.previous, self.page_label, self.next):
            navigation.addWidget(widget)
        navigation.addStretch()
        navigation.addWidget(close)
        layout.addLayout(navigation)

        self.save_notice = QtWidgets.QLabel()
        self.save_notice.setWordWrap(True)
        self.save_notice.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        layout.addWidget(self.save_notice)
        writer.finished.connect(self._on_saved)
        self._show_page(0)
        self._update_save_notice()
        self.resize(1020, 640)

    def _show_page(self, page):
        if not 0 <= page < self.page_count:
            return
        self.page = page
        while self.grid.count():
            tile = self.grid.takeAt(0).widget()
            tile.hide()
            tile.deleteLater()
        self.tiles.clear()
        start = page * self.page_size
        for index, image in enumerate(self.images[start:start + self.page_size]):
            tile = _QAImageTile(image.path)
            if tile.isEnabled():
                tile.clicked.connect(lambda checked=False, key=image.key: self._cycle_rating(key))
            self.grid.addWidget(tile, *divmod(index, self.columns))
            self.tiles[image.key] = tile
            self._update_tile(image.key)
        self.previous.setEnabled(page > 0)
        self.next.setEnabled(page + 1 < self.page_count)
        self.page_label.setText(f"Page {page + 1} of {self.page_count}")

    def _update_tile(self, key):
        tile = self.tiles.get(key)
        if tile is None:
            return
        subject, task, run, _ = key
        status = self.ratings[key] if tile.isEnabled() else "Image unavailable"
        tile.setText(f"{subject} · {task}\n{run.replace('_', ' · ')}\n{status}")
        color = _STATUS_COLORS.get(status, _STATUS_COLORS["Neutral"])
        tile.setStyleSheet(
            f"QToolButton {{ border: {_TILE_BORDER}px solid {color}; padding: {_TILE_PADDING}px; }}"
        )

    def _cycle_rating(self, key):
        status = _NEXT_STATUS[self.ratings[key]]
        self.ratings[key] = status
        self._update_tile(key)
        self.writer.submit(self.log_path, key, status)
        self._update_save_notice()

    def _on_saved(self, path, key, status, error):
        if path != self.log_path:
            return
        if error is not None:
            self._save_errors[key] = error
        else:
            self._save_errors.pop(key, None)
            if key in self.ratings and self.writer.pending_status(path, key) is None:
                self.ratings[key] = status
                self._update_tile(key)
        self._update_save_notice()

    def _update_save_notice(self):
        pending = self.writer.pending_count(self.log_path)
        messages = [f"Saving {pending} rating(s)…"] if pending else []
        if self._save_errors:
            key = next(reversed(self._save_errors))
            messages.append(f"Could not save {' / '.join(key)} to {self.log_path}\n"
                            f"{self._save_errors[key]}")
        self.save_notice.setText("\n".join(messages))
