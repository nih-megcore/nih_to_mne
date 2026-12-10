#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 10 13:45:31 2024

@author: jstout


Layout:
    BIDS_project_window: 
        Freesurfer - Run all outstanding freesurfer processing
        MRIprep - Run all mri preprocessing on outstanding subjects
        Add Dataset - Open the dataset staging and BIDS import workflow
        Next/Prev - Page Numbers
    Subject_Tile: 
        BIDS_root lookup
        QA file - QA-s the MEG tasks per subject
    Subject_GUI: 
        Subject specific parameters.  Summary+Triax+3Dcoreg+MEG plotting

"""

from nih2mne.GUI.qt_compat import QtCore, QtGui, QtWidgets
from nih2mne.GUI.analysis_qa_viewer import QAImageSelectionDialog, QAImageViewer, QAStatusWriter

QApplication = QtWidgets.QApplication
QMainWindow = QtWidgets.QMainWindow
QWidget = QtWidgets.QWidget
QGridLayout = QtWidgets.QGridLayout
QHBoxLayout = QtWidgets.QHBoxLayout
QVBoxLayout = QtWidgets.QVBoxLayout
QPushButton = QtWidgets.QPushButton
QLabel = QtWidgets.QLabel
QComboBox = QtWidgets.QComboBox
QLineEdit = QtWidgets.QLineEdit
QMessageBox = QtWidgets.QMessageBox
QCheckBox = QtWidgets.QCheckBox

import csv
import sys
import shlex
import shutil
import subprocess
import tempfile
from nih2mne.dataQA.bids_project_interface import subject_bids_info, bids_project, run_sbatch
import os, os.path as op
import numpy as np
from nih2mne.utilities.montages import montages
from nih2mne.utilities.fast_head_surface import (
    find_head_surface,
    make_fast_head_surface,
)
from nih2mne.dataQA.qa_config_reader import qa_dataset, read_yml
from nih2mne.dataQA.analysis_images import build_qa_command, load_qa_script, qa_output_root
import glob
import time
QTimer = QtCore.QTimer
import hashlib
from pathlib import Path
import ast
import math
import re

from nih2mne.proc.derivative_review import (
    ProcessingScriptError,
    analyze_processing_script,
    artifact_copy_text,
    artifact_load_statement,
    build_debug_script,
    evaluate_dataset,
    find_processing_failure,
)

DATPROC_DIR = op.expanduser('~/megcore/datproc')


def git_blob_hash(filepath: str) -> str:
    "Confirm the process file has not changed"
    data = Path(filepath).read_bytes()
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def _extract_literal_string_assignments(filepath, variable_names):
    "Helper function to pull information out of logfile"
    try:
        tree = ast.parse(Path(filepath).read_text())
    except (OSError, SyntaxError, UnicodeDecodeError):
        return {}

    assignments = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        target_name = node.targets[0].id
        if target_name not in variable_names:
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            assignments[target_name] = node.value.value
    return assignments


def extract_processing_log_info(filepath):
    assignments = _extract_literal_string_assignments(filepath, {'project'})
    project_name = assignments.get('project')
    if project_name == None:
        return None

    try:
        file_text = Path(filepath).read_text()
    except (OSError, UnicodeDecodeError):
        return None

    log_name = None
    for line in file_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith('log_fname'):
            continue
        quote_char = '"' if '"' in stripped else "'"
        if quote_char not in stripped:
            continue
        try:
            candidate = stripped.split(quote_char)[1]
        except IndexError:
            continue
        if candidate.lower().endswith('.log'):
            log_name = op.basename(candidate)
            break
    if log_name == None:
        return None

    return dict(project=project_name, logfile_name=log_name)


def get_subject_processing_logfile(bids_root, subject_name, processing_file):
    log_info = extract_processing_log_info(processing_file)
    if log_info == None:
        return None
    subject_dirname = subject_name if str(subject_name).startswith('sub-') else f'sub-{subject_name}'
    return op.join(bids_root, 'derivatives', log_info['project'], 'logging',
                   subject_dirname, log_info['logfile_name'])


def get_subject_processing_status(logfile, processing_hash):
    if (logfile == None) or (processing_hash == None) or (not op.isfile(logfile)):
        return ''
    try:
        log_text = Path(logfile).read_text()
    except (OSError, UnicodeDecodeError):
        return ''

    start_marker = f'START :: {processing_hash}'
    finish_marker = f'FINISHED :: {processing_hash}'
    has_start = start_marker in log_text
    has_finish = finish_marker in log_text
    if has_start and has_finish:
        return '(SUCCESS)'
    if has_start:
        return '(ERROR)'
    return ''


def get_task_datproc_files(task_name, datproc_dir=DATPROC_DIR):
    if (task_name == None) or (str(task_name).strip() == ''):
        return []
    if not op.isdir(datproc_dir):
        return []

    matching_files = []
    for fname in os.listdir(datproc_dir):
        if op.basename(fname).split('_')[0].lower() == str(task_name).lower():
            matching_files.append(fname)
    return sorted(matching_files, reverse=True)


def get_datproc_mri(bids_info):
    """Return the QA-selected MRI path when it is ready for processing."""

    subject = getattr(bids_info, 'subject', 'Unknown subject')
    mri_fname = getattr(bids_info, 'mri', None)
    if mri_fname is None:
        raise ValueError(f'{subject}: no MRI is selected')
    if mri_fname == 'Multiple':
        raise ValueError(f'{subject}: multiple MRIs are unresolved')

    mri_fname = os.fspath(mri_fname)
    mri_qa = getattr(bids_info, 'mri_json_qa', None)
    if mri_qa != 'GOOD':
        raise ValueError(f'{subject}: MRI fiducial QA is {mri_qa!r}')
    if not op.isfile(mri_fname):
        raise ValueError(f'{subject}: selected MRI does not exist: {mri_fname}')
    return mri_fname


def build_datproc_command(processing_file, dataset_fname, mri_fname):
    if ((processing_file == None) or (dataset_fname == None) or
            (mri_fname == None)):
        raise ValueError(
            'processing_file, dataset_fname, and mri_fname are required')

    quoted_processing_file = shlex.quote(os.fspath(processing_file))
    quoted_dataset = shlex.quote(os.fspath(dataset_fname))
    quoted_mri = shlex.quote(os.fspath(mri_fname))
    if str(processing_file).endswith('.py'):
        return (f'{shlex.quote(sys.executable)} {quoted_processing_file} '
                f'{quoted_dataset} -mri {quoted_mri}')
    else:
        return f'{quoted_processing_file} {quoted_dataset} -mri {quoted_mri}'


def collect_task_datasets(bids_project, task_name):
    if (bids_project == None) or (task_name == None) or (str(task_name).strip() == ''):
        return []

    matched_datasets = []
    for subject, bids_info in bids_project.subjects.items():
        for dset in bids_info.meg_list:
            if dset.task == task_name:
                matched_datasets.append((subject, bids_info, dset))
    return matched_datasets


def submit_datproc_job(processing_file, dataset_fname, mri_fname,
                       subject_name, task_name,
                       log_root=None, mem=8, threads=2, time_limit='24:00:00'):
    cmd = build_datproc_command(processing_file, dataset_fname, mri_fname)
    if log_root == None:
        log_root = os.getcwd()
    logfile_prefix = f'datproc_{subject_name}_{task_name}'
    return run_sbatch(cmd, mem=mem, threads=threads,
                      time=time_limit,
                      logdir=op.join(log_root, 'logdir'),
                      logfile_prefix=logfile_prefix)


def _submit_swarm(commands, log_root, mem, threads, time_limit,
                  swarm_executable, bundle_size=None):
    swarmfile_path = None
    try:
        logdir = Path(log_root) / 'logdir'
        logdir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', prefix='datproc_',
                suffix='.swarm', delete=False) as swarmfile:
            swarmfile_path = Path(swarmfile.name)
            swarmfile.write('\n'.join(commands) + '\n')

        command = [
            os.fspath(swarm_executable),
            '-f', os.fspath(swarmfile_path),
            '-t', str(threads),
            '-g', str(mem),
            '--logdir', os.fspath(logdir),
            '--time', str(time_limit),
        ]
        if bundle_size is not None:
            command.extend(('--bundle', str(bundle_size), '--no-comment'))
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding='utf-8',
        )
    finally:
        if swarmfile_path is not None:
            swarmfile_path.unlink(missing_ok=True)


def submit_datproc_swarm(commands, log_root=None, mem=8, threads=2,
                         time_limit='24:00:00', swarm_executable='swarm'):
    """Submit one datproc command per Swarm subjob."""
    if not commands:
        return None
    try:
        submission = _submit_swarm(
            commands, log_root if log_root is not None else os.getcwd(),
            mem, threads, time_limit, swarm_executable,
        )
    except OSError as error:
        print(f'swarm error: {error}')
        return None

    if submission.returncode == 0:
        print(f'swarm job id: {submission.stdout}')
        return submission.stdout
    print(f'swarm error: {submission.stderr}')
    return None


_SUBJECT_ID_COLUMN_NAMES = {
    'bidsid',
    'bidsids',
    'participantid',
    'subject',
    'subjectid',
}

_INCLUDED_COLOR = '#2e7d32'
_EXCLUDED_COLOR = '#c62828'


def read_subject_ids_file(filepath):
    """Read and normalize BIDS subject IDs from a CSV or TSV file."""
    with open(filepath, 'r', encoding='utf-8-sig', newline='') as fid:
        sample = fid.read(8192)
        fid.seek(0)
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=',\t').delimiter
        except csv.Error:
            delimiter = '\t' if sample.count('\t') > sample.count(',') else ','
        rows = [row for row in csv.reader(fid, delimiter=delimiter, strict=True)
                if any(cell.strip() for cell in row)]

    if not rows:
        return []

    header_index = None
    for index, value in enumerate(rows[0]):
        column_name = re.sub(r'[^a-z0-9]+', '', value.strip().lower())
        if column_name in _SUBJECT_ID_COLUMN_NAMES:
            header_index = index
            break

    column_index = 0 if header_index is None else header_index
    data_rows = rows if header_index is None else rows[1:]
    subject_ids = []
    seen = set()
    for row in data_rows:
        if column_index >= len(row):
            continue
        subject = row[column_index].strip()
        if not subject:
            continue
        if subject.lower().startswith('sub-'):
            subject = f'sub-{subject[4:]}'
        else:
            subject = f'sub-{subject}'
        if subject not in seen:
            subject_ids.append(subject)
            seen.add(subject)
    return subject_ids


class SubjectSelectionDialog(QtWidgets.QDialog):
    def __init__(self, subjects, selected_subjects, subject_statuses=None, parent=None):
        super().__init__(parent)
        self.subjects = list(subjects)
        self.selected_subjects = set(selected_subjects)
        self.subject_statuses = subject_statuses or {}
        self.included_icon = self._make_state_icon(_INCLUDED_COLOR)
        self.excluded_icon = self._make_state_icon(_EXCLUDED_COLOR)
        self.setWindowTitle('Select Subjects')
        self.resize(420, 480)

        main_layout = QVBoxLayout()

        top_buttons_layout = QHBoxLayout()
        self.b_select_all = QPushButton('Select All')
        self.b_select_all.clicked.connect(self.select_all)
        top_buttons_layout.addWidget(self.b_select_all)
        self.b_unselect_all = QPushButton('Unselect All')
        self.b_unselect_all.clicked.connect(self.unselect_all)
        top_buttons_layout.addWidget(self.b_unselect_all)
        self.b_load_csv = QPushButton('Load CSV')
        self.b_load_csv.clicked.connect(self.load_subject_file)
        top_buttons_layout.addWidget(self.b_load_csv)
        main_layout.addLayout(top_buttons_layout)

        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_widget = QWidget()
        self.subject_layout = QVBoxLayout()
        self.subject_layout.setContentsMargins(0, 0, 0, 0)

        self.subject_buttons = {}
        for subject in self.subjects:
            row_layout = QHBoxLayout()
            row_layout.addWidget(QLabel(subject))
            status_label = QLabel(self.subject_statuses.get(subject, ''))
            row_layout.addWidget(status_label)
            row_layout.addStretch()

            button = QPushButton()
            button.setIconSize(QtCore.QSize(10, 10))
            button.clicked.connect(lambda _, subj=subject: self.toggle_subject(subj))
            row_layout.addWidget(button)
            self.subject_layout.addLayout(row_layout)
            self.subject_buttons[subject] = button
        self.subject_layout.addStretch()
        self.refresh_buttons()

        scroll_widget.setLayout(self.subject_layout)
        scroll_area.setWidget(scroll_widget)
        main_layout.addWidget(scroll_area)

        bottom_buttons_layout = QHBoxLayout()
        self.b_apply = QPushButton('Apply')
        self.b_apply.clicked.connect(self.accept)
        bottom_buttons_layout.addWidget(self.b_apply)
        self.b_cancel = QPushButton('Cancel')
        self.b_cancel.clicked.connect(self.reject)
        bottom_buttons_layout.addWidget(self.b_cancel)
        main_layout.addLayout(bottom_buttons_layout)

        self.setLayout(main_layout)

    @staticmethod
    def _make_state_icon(color):
        pixmap = QtGui.QPixmap(10, 10)
        pixmap.fill(QtGui.QColor(color))
        return QtGui.QIcon(pixmap)

    def select_all(self):
        self.selected_subjects = set(self.subjects)
        self.refresh_buttons()

    def unselect_all(self):
        self.selected_subjects = set()
        self.refresh_buttons()

    def load_subject_file(self):
        filepath, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            'Load BIDS subject IDs',
            '',
            'Subject lists (*.csv *.tsv *.txt);;All files (*)',
        )
        if not filepath:
            return

        try:
            requested_subjects = read_subject_ids_file(filepath)
        except (OSError, UnicodeError, csv.Error) as error:
            QMessageBox.warning(
                self,
                'Could Not Load Subject IDs',
                f'Could not read subject IDs from:\n{filepath}\n\n{error}',
            )
            return

        if not requested_subjects:
            QMessageBox.warning(
                self,
                'No Subject IDs Found',
                f'No BIDS subject IDs were found in:\n{filepath}',
            )
            return

        available_subjects = set(self.subjects)
        self.selected_subjects = {
            subject for subject in requested_subjects
            if subject in available_subjects
        }
        self.refresh_buttons()

        missing_subjects = [
            subject for subject in requested_subjects
            if subject not in available_subjects
        ]
        if missing_subjects:
            QMessageBox.warning(
                self,
                'Subjects Not Found',
                'The following BIDS IDs are not present in the current '
                'subject list:\n\n' + '\n'.join(missing_subjects),
            )

    def toggle_subject(self, subject):
        if subject in self.selected_subjects:
            self.selected_subjects.remove(subject)
        else:
            self.selected_subjects.add(subject)
        self.refresh_buttons()

    def refresh_buttons(self):
        for subject, button in self.subject_buttons.items():
            if subject in self.selected_subjects:
                button.setText('Included')
                button.setIcon(self.included_icon)
            else:
                button.setText('Excluded')
                button.setIcon(self.excluded_icon)

    def get_selected_subjects(self):
        return [subject for subject in self.subjects
                if subject in self.selected_subjects]


class DatprocSubmissionDialog(QtWidgets.QDialog):
    def __init__(self, subject_gui):
        super().__init__(subject_gui)
        self.subject_gui = subject_gui
        self.bids_info = subject_gui.bids_info
        self.setWindowTitle('Submit Datproc Job')

        main_layout = QVBoxLayout()
        self.l_task_info = QLabel()
        self.l_dataset_info = QLabel()
        self.l_match_status = QLabel()
        self.l_cmd_preview = QLabel()
        self.l_cmd_preview.setWordWrap(True)

        main_layout.addWidget(self.l_task_info)
        main_layout.addWidget(self.l_dataset_info)

        datproc_dir_layout = QHBoxLayout()
        datproc_dir_layout.addWidget(QLabel('Datproc Dir'))
        self.b_datproc_dir = QLineEdit(DATPROC_DIR)
        datproc_dir_layout.addWidget(self.b_datproc_dir)
        self.b_refresh = QPushButton('Refresh')
        self.b_refresh.clicked.connect(self.refresh_matches)
        datproc_dir_layout.addWidget(self.b_refresh)
        main_layout.addLayout(datproc_dir_layout)

        processing_file_layout = QHBoxLayout()
        processing_file_layout.addWidget(QLabel('Processing File'))
        self.b_processing_file = QComboBox()
        self.b_processing_file.currentIndexChanged.connect(self.update_command_preview)
        processing_file_layout.addWidget(self.b_processing_file)
        main_layout.addLayout(processing_file_layout)
        main_layout.addWidget(self.l_match_status)

        resources_layout = QHBoxLayout()
        resources_layout.addWidget(QLabel('Mem(GB)'))
        self.b_mem = QLineEdit('8')
        resources_layout.addWidget(self.b_mem)
        resources_layout.addWidget(QLabel('Threads'))
        self.b_threads = QLineEdit('2')
        resources_layout.addWidget(self.b_threads)
        resources_layout.addWidget(QLabel('Time'))
        self.b_time = QLineEdit('24:00:00')
        resources_layout.addWidget(self.b_time)
        main_layout.addLayout(resources_layout)

        main_layout.addWidget(QLabel('Command Preview'))
        main_layout.addWidget(self.l_cmd_preview)

        button_layout = QHBoxLayout()
        self.b_submit = QPushButton('Submit')
        self.b_submit.clicked.connect(self.submit_job)
        button_layout.addWidget(self.b_submit)
        self.b_close = QPushButton('Close')
        self.b_close.clicked.connect(self.close)
        button_layout.addWidget(self.b_close)
        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)
        self.refresh_matches()

    def get_selected_processing_path(self):
        current_file = self.b_processing_file.currentText().strip()
        datproc_dir = self.b_datproc_dir.text().strip()
        if (current_file == '') or (datproc_dir == ''):
            return None
        return op.join(datproc_dir, current_file)

    def refresh_matches(self):
        current_task = self.subject_gui.get_current_task()
        current_dataset = self.subject_gui.get_current_meg_dataset()
        dataset_name = getattr(current_dataset, 'fname', '')

        self.l_task_info.setText(f'Task: {current_task}')
        self.l_dataset_info.setText(f'Dataset: {dataset_name}')

        datproc_dir = self.b_datproc_dir.text().strip()
        self.b_processing_file.clear()
        task_files = get_task_datproc_files(current_task, datproc_dir=datproc_dir)
        if len(task_files) > 0:
            self.b_processing_file.addItems(task_files)
            self.l_match_status.setText(f'Found {len(task_files)} matching processing files')
            self.b_submit.setEnabled(True)
        else:
            self.l_match_status.setText(f'No processing files found in {datproc_dir}')
            self.b_submit.setEnabled(False)
        self.update_command_preview()

    def update_command_preview(self):
        processing_path = self.get_selected_processing_path()
        dataset_path = self.subject_gui.get_current_meg_dataset().rel_path
        if processing_path == None:
            self.l_cmd_preview.setText('No matching processing file selected')
            return
        try:
            mri_path = get_datproc_mri(self.bids_info)
            cmd = build_datproc_command(processing_path, dataset_path, mri_path)
            self.b_submit.setEnabled(True)
        except ValueError as error:
            self.b_submit.setEnabled(False)
            cmd = f'Cannot submit datproc: {error}'
        self.l_cmd_preview.setText(cmd)

    def submit_job(self):
        datproc_dir = self.b_datproc_dir.text().strip()
        if not op.isdir(datproc_dir):
            QMessageBox.warning(self, 'Datproc Not Found',
                                f'Datproc directory does not exist:\n{datproc_dir}')
            return

        processing_path = self.get_selected_processing_path()
        if processing_path == None:
            QMessageBox.warning(self, 'No Processing File',
                                'No task-matched processing file is selected')
            return

        try:
            mri_path = get_datproc_mri(self.bids_info)
        except ValueError as error:
            QMessageBox.warning(self, 'MRI Not Ready', str(error))
            return

        try:
            mem = int(self.b_mem.text().strip())
            threads = int(self.b_threads.text().strip())
        except ValueError:
            QMessageBox.warning(self, 'Invalid Resources',
                                'Memory and threads must be integers')
            return

        dataset = self.subject_gui.get_current_meg_dataset()
        log_root = getattr(self.bids_info, 'bids_root', os.getcwd())
        outcode = submit_datproc_job(processing_path, dataset.rel_path, mri_path,
                                     subject_name=self.bids_info.subject,
                                     task_name=dataset.task,
                                     log_root=log_root,
                                     mem=mem, threads=threads,
                                     time_limit=self.b_time.text().strip())
        if outcode != None:
            QMessageBox.information(self, 'Submitted',
                                    f'Submitted job for task {dataset.task}\n'
                                    f'{str(outcode).strip()}\n'
                                    f'MRI: {mri_path}\nMRI QA: GOOD')
            self.accept()
        else:
            QMessageBox.warning(self, 'Submission Failed',
                                'Slurm submission failed. Check terminal output for details.')


class ProjectDatprocSubmissionDialog(QtWidgets.QDialog):
    def __init__(self, project_window):
        super().__init__(project_window)
        self.project_window = project_window
        self.bids_project = project_window.bids_project
        self.matched_subjects = []
        self.selected_subjects = set()
        self.selected_processing_hash = None
        self.setWindowTitle('Submit Project Datproc Jobs')

        main_layout = QVBoxLayout()

        task_layout = QHBoxLayout()
        task_layout.addWidget(QLabel('Task'))
        self.b_task_name = QComboBox()
        self.b_task_name.addItems(self.project_window.get_available_task_names())
        self.b_task_name.currentIndexChanged.connect(self.refresh_matches)
        task_layout.addWidget(self.b_task_name)
        main_layout.addLayout(task_layout)

        datproc_dir_layout = QHBoxLayout()
        datproc_dir_layout.addWidget(QLabel('Datproc Dir'))
        self.b_datproc_dir = QLineEdit(DATPROC_DIR)
        datproc_dir_layout.addWidget(self.b_datproc_dir)
        self.b_refresh = QPushButton('Refresh')
        self.b_refresh.clicked.connect(self.refresh_matches)
        datproc_dir_layout.addWidget(self.b_refresh)
        main_layout.addLayout(datproc_dir_layout)

        procfile_layout = QHBoxLayout()
        procfile_layout.addWidget(QLabel('Processing File'))
        self.b_processing_file = QComboBox()
        self.b_processing_file.currentIndexChanged.connect(self.on_processing_file_changed)
        procfile_layout.addWidget(self.b_processing_file)
        main_layout.addLayout(procfile_layout)

        dataset_layout = QHBoxLayout()
        self.l_dataset_count = QLabel()
        dataset_layout.addWidget(self.l_dataset_count)
        self.b_select_subjects = QPushButton('Select Subjects')
        self.b_select_subjects.clicked.connect(self.open_subject_selector)
        dataset_layout.addWidget(self.b_select_subjects)
        main_layout.addLayout(dataset_layout)
        self.l_match_status = QLabel()
        self.l_cmd_preview = QLabel()
        self.l_cmd_preview.setWordWrap(True)
        main_layout.addWidget(self.l_match_status)

        resources_layout = QHBoxLayout()
        resources_layout.addWidget(QLabel('Mem(GB)'))
        self.b_mem = QLineEdit('8')
        resources_layout.addWidget(self.b_mem)
        resources_layout.addWidget(QLabel('Threads'))
        self.b_threads = QLineEdit('2')
        resources_layout.addWidget(self.b_threads)
        resources_layout.addWidget(QLabel('Time'))
        self.b_time = QLineEdit('24:00:00')
        resources_layout.addWidget(self.b_time)
        main_layout.addLayout(resources_layout)

        main_layout.addWidget(QLabel('Command Preview'))
        main_layout.addWidget(self.l_cmd_preview)

        button_layout = QHBoxLayout()
        self.b_submit = QPushButton('Submit Selected')
        self.b_submit.clicked.connect(self.submit_jobs)
        button_layout.addWidget(self.b_submit)
        self.b_close = QPushButton('Close')
        self.b_close.clicked.connect(self.close)
        button_layout.addWidget(self.b_close)
        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)
        self.refresh_matches()

    def get_selected_task(self):
        return self.b_task_name.currentText().strip()

    def get_selected_processing_path(self):
        current_file = self.b_processing_file.currentText().strip()
        datproc_dir = self.b_datproc_dir.text().strip()
        if (current_file == '') or (datproc_dir == ''):
            return None
        return op.join(datproc_dir, current_file)

    def get_selected_task_datasets(self):
        return collect_task_datasets(self.bids_project, self.get_selected_task())

    def get_matching_subjects(self, datasets):
        return sorted({subject for subject, _, _ in datasets})

    def sync_subject_selection(self, matched_subjects):
        matched_subjects = list(matched_subjects)
        if set(matched_subjects) != set(self.matched_subjects):
            self.selected_subjects = set(matched_subjects)
        else:
            self.selected_subjects = {subject for subject in self.selected_subjects
                                      if subject in matched_subjects}
        self.matched_subjects = matched_subjects

    def get_selected_datasets(self):
        datasets = self.get_selected_task_datasets()
        return [item for item in datasets if item[0] in self.selected_subjects]

    def partition_selected_datasets(self):
        """Split selected datasets into runnable jobs and MRI-skipped subjects."""

        runnable = []
        skipped = {}
        for subject, bids_info, dataset in self.get_selected_datasets():
            try:
                mri_path = get_datproc_mri(bids_info)
            except ValueError as error:
                skipped.setdefault(subject, str(error))
                continue
            runnable.append((subject, bids_info, dataset, mri_path))
        return runnable, skipped

    @staticmethod
    def format_mri_skips(skipped):
        if not skipped:
            return []
        lines = [f'Skipped for MRI readiness: {len(skipped)} subject(s)']
        lines.extend(skipped.values())
        return lines

    def on_processing_file_changed(self):
        self.selected_processing_hash = None
        self.update_summary()

    def capture_processing_file_hash(self):
        processing_path = self.get_selected_processing_path()
        if processing_path == None:
            self.selected_processing_hash = None
            return None
        if not op.isfile(processing_path):
            self.selected_processing_hash = None
            QMessageBox.warning(self, 'Processing File Not Found',
                                f'Processing file does not exist:\n{processing_path}')
            return None
        try:
            self.selected_processing_hash = git_blob_hash(processing_path)
        except OSError as exc:
            self.selected_processing_hash = None
            QMessageBox.warning(self, 'Processing File Error',
                                f'Could not read processing file:\n{processing_path}\n\n{exc}')
            return None
        return self.selected_processing_hash

    def confirm_processing_file_unchanged(self):
        if self.selected_processing_hash == None:
            return True
        processing_path = self.get_selected_processing_path()
        if processing_path == None or (not op.isfile(processing_path)):
            QMessageBox.warning(self, 'Processing File Changed',
                                'The selected processing file is no longer available. '
                                'Re-open Select Subjects to refresh it.')
            return False
        try:
            current_hash = git_blob_hash(processing_path)
        except OSError as exc:
            QMessageBox.warning(self, 'Processing File Error',
                                f'Could not read processing file:\n{processing_path}\n\n{exc}')
            return False
        if current_hash != self.selected_processing_hash:
            QMessageBox.warning(self, 'Processing File Changed',
                                'The selected processing file changed after subjects were chosen. '
                                'Re-open Select Subjects to confirm the new file contents.')
            return False
        return True

    def get_subject_processing_statuses(self):
        processing_path = self.get_selected_processing_path()
        processing_hash = self.selected_processing_hash
        if (processing_path == None) or (processing_hash == None):
            return {}

        subject_statuses = {}
        bids_root = getattr(self.bids_project, 'bids_root', None)
        if bids_root == None:
            return subject_statuses

        for subject in self.matched_subjects:
            logfile = get_subject_processing_logfile(bids_root, subject, processing_path)
            subject_statuses[subject] = get_subject_processing_status(logfile, processing_hash)
        return subject_statuses

    def get_subject_selector_initial_selection(self, subject_statuses):
        initial_selection = set(self.selected_subjects)
        if initial_selection != set(self.matched_subjects):
            return initial_selection
        return {
            subject for subject in initial_selection
            if subject_statuses.get(subject, '') not in {'(ERROR)', '(SUCCESS)'}
        }

    def open_subject_selector(self):
        if len(self.matched_subjects) == 0:
            QMessageBox.information(self, 'No Matching Subjects',
                                    'No matching subjects are available for selection.')
            return
        if self.capture_processing_file_hash() == None:
            return

        subject_statuses = self.get_subject_processing_statuses()
        initial_selection = self.get_subject_selector_initial_selection(subject_statuses)
        dialog = SubjectSelectionDialog(self.matched_subjects,
                                        initial_selection,
                                        subject_statuses=subject_statuses,
                                        parent=self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.selected_subjects = set(dialog.get_selected_subjects())
            self.update_summary()

    def refresh_matches(self):
        task_name = self.get_selected_task()
        datproc_dir = self.b_datproc_dir.text().strip()
        datasets = self.get_selected_task_datasets()
        self.sync_subject_selection(self.get_matching_subjects(datasets))
        self.selected_processing_hash = None
        self.b_processing_file.clear()
        task_files = get_task_datproc_files(task_name, datproc_dir=datproc_dir)
        if len(task_files) > 0:
            self.b_processing_file.addItems(task_files)
            self.l_match_status.setText(f'Found {len(task_files)} matching processing files')
        else:
            self.l_match_status.setText(f'No processing files found in {datproc_dir}')
        self.update_summary()

    def update_summary(self):
        datasets = self.get_selected_task_datasets()
        selected_datasets = self.get_selected_datasets()
        runnable, skipped = self.partition_selected_datasets()
        runnable_subjects = {subject for subject, _, _, _ in runnable}
        self.l_dataset_count.setText(
            f'Matching datasets in project: {len(datasets)} '
            f'(subjects selected: {len(self.selected_subjects)}/{len(self.matched_subjects)}; '
            f'runnable: {len(runnable_subjects)}; MRI skipped: {len(skipped)})'
        )
        self.b_select_subjects.setEnabled(len(self.matched_subjects) > 0)
        self.b_submit.setEnabled((self.get_selected_processing_path() != None) and
                                 (len(selected_datasets) > 0))
        processing_path = self.get_selected_processing_path()
        if processing_path == None:
            self.l_cmd_preview.setText('No task-matched processing file selected')
            return
        if len(datasets) == 0:
            self.l_cmd_preview.setText('No project datasets match the selected task')
            return
        if len(selected_datasets) == 0:
            self.l_cmd_preview.setText('No subjects are selected for batch processing')
            return

        if len(runnable) == 0:
            self.l_cmd_preview.setText(
                '\n'.join(['No selected subjects have a processing-ready MRI'] +
                          self.format_mri_skips(skipped)))
            return

        _, _, dset, mri_path = runnable[0]
        preview = build_datproc_command(processing_path, dset.rel_path, mri_path)
        if skipped:
            preview += f'\nMRI-skipped subjects: {len(skipped)}'
        self.l_cmd_preview.setText(preview)

    def submit_jobs(self):
        datproc_dir = self.b_datproc_dir.text().strip()
        if not op.isdir(datproc_dir):
            QMessageBox.warning(self, 'Datproc Not Found',
                                f'Datproc directory does not exist:\n{datproc_dir}')
            return

        processing_path = self.get_selected_processing_path()
        if processing_path == None:
            QMessageBox.warning(self, 'No Processing File',
                                'No task-matched processing file is selected')
            return
        if not self.confirm_processing_file_unchanged():
            return

        selected_datasets = self.get_selected_datasets()
        if len(selected_datasets) == 0:
            QMessageBox.warning(self, 'No Selected Datasets',
                                f'No selected project datasets were found for task {self.get_selected_task()}')
            return

        datasets, skipped_subjects = self.partition_selected_datasets()
        if len(datasets) == 0:
            QMessageBox.warning(
                self,
                'No Processing-Ready MRIs',
                '\n'.join(['No slurm jobs were submitted.'] +
                          self.format_mri_skips(skipped_subjects)),
            )
            return

        try:
            mem = int(self.b_mem.text().strip())
            threads = int(self.b_threads.text().strip())
        except ValueError:
            QMessageBox.warning(self, 'Invalid Resources',
                                'Memory and threads must be integers')
            return

        log_root = getattr(self.bids_project, 'bids_root', os.getcwd())
        swarm_executable = shutil.which('swarm')
        if swarm_executable is not None:
            commands = [
                build_datproc_command(
                    processing_path,
                    dset.rel_path,
                    mri_path,
                )
                for _, _, dset, mri_path in datasets
            ]
            outcode = submit_datproc_swarm(
                commands,
                log_root=log_root,
                mem=mem,
                threads=threads,
                time_limit=self.b_time.text().strip(),
                swarm_executable=swarm_executable,
            )
            if outcode is not None:
                summary = [
                    f'Submitted swarm with {len(commands)} datproc jobs '
                    f'for task {self.get_selected_task()}',
                ]
                job_output = str(outcode).strip()
                if job_output:
                    summary.append(job_output)
                submitted_subjects = list(dict.fromkeys(
                    subject for subject, _, _, _ in datasets))
                summary.extend(submitted_subjects[:5])
                if len(submitted_subjects) > 5:
                    summary.append('...')
                summary.extend(self.format_mri_skips(skipped_subjects))
                QMessageBox.information(
                    self, 'Submitted', '\n'.join(summary))
                self.accept()
            else:
                summary = [
                    'No swarm jobs were submitted. '
                    'Check terminal output for details.',
                ]
                summary.extend(self.format_mri_skips(skipped_subjects))
                QMessageBox.warning(
                    self, 'Submission Failed', '\n'.join(summary))
            return

        submitted_jobs = []
        failed_jobs = []
        for subject, _, dset, mri_path in datasets:
            outcode = submit_datproc_job(processing_path, dset.rel_path, mri_path,
                                         subject_name=subject,
                                         task_name=dset.task,
                                         log_root=log_root,
                                         mem=mem, threads=threads,
                                         time_limit=self.b_time.text().strip())
            if outcode != None:
                submitted_jobs.append(subject)
            else:
                failed_jobs.append(subject)

        if len(submitted_jobs) > 0:
            summary = [f'Submitted {len(submitted_jobs)} datproc jobs for task {self.get_selected_task()}']
            submitted_subjects = list(dict.fromkeys(submitted_jobs))
            summary.extend(submitted_subjects[:5])
            if len(submitted_subjects) > 5:
                summary.append('...')
            if len(failed_jobs) > 0:
                summary.append(f'Failed submissions: {len(failed_jobs)}')
                summary.extend(f'{subject}: SLURM submission failed'
                               for subject in failed_jobs)
            summary.extend(self.format_mri_skips(skipped_subjects))
            QMessageBox.information(self, 'Submitted', '\n'.join(summary))
            self.accept()
        else:
            summary = ['No slurm jobs were submitted. Check terminal output for details.']
            summary.extend(f'{subject}: SLURM submission failed'
                           for subject in failed_jobs)
            summary.extend(self.format_mri_skips(skipped_subjects))
            QMessageBox.warning(self, 'Submission Failed', '\n'.join(summary))


def _run_qa_jobs(jobs, qa_root, report):
    """Submit or run one QA command per selected dataset."""
    logdir = qa_root / 'logdir'
    logdir.mkdir(parents=True, exist_ok=True)
    swarm = shutil.which('swarm')
    if swarm:
        commands = [shlex.join(command) for _, command in jobs]
        if any('\n' in command or '\r' in command for command in commands):
            raise ValueError('Swarm requires paths without line breaks')
        submission = _submit_swarm(
            commands, qa_root, 8, 2, '02:00:00', swarm, bundle_size=5,
        )
        if submission.returncode:
            raise RuntimeError(submission.stderr.strip() or 'Swarm submission failed')
        report(f'Submitted {len(jobs)} runs in one Swarm job\n{submission.stdout.strip()}')
        return f'Swarm submitted. Logs in {logdir}'

    sbatch = shutil.which('sbatch')
    successful = 0
    for label, command in jobs:
        try:
            if sbatch:
                result = subprocess.run(
                    [
                        sbatch, '--parsable', '--job-name=meg-qa', '--mem=8G',
                        '--cpus-per-task=2', '--time=02:00:00',
                        f'--output={logdir / "qa-%j.log"}', '--wrap', shlex.join(command),
                    ],
                    capture_output=True, text=True, encoding='utf-8',
                )
                if result.returncode:
                    report(f'{label}\n{result.stderr.strip() or "Slurm submission failed"}')
                else:
                    job_id = result.stdout.strip().split(';', 1)[0]
                    report(f'{label}\nSlurm job {job_id}. Log {logdir / f"qa-{job_id}.log"}')
            else:
                report(f'Rendering {label}')
                with tempfile.NamedTemporaryFile(
                    prefix='qa-local-', suffix='.log', dir=logdir, delete=False,
                ) as logfile:
                    result = subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT)
                with open(logfile.name, encoding='utf-8', errors='replace') as stream:
                    summary = [line.rstrip() for line in stream
                               if line.startswith(('QA RESULT:', 'QA FAILED:'))]
                if not summary:
                    summary = [f'Render worker exited with code {result.returncode}']
                report('\n'.join([label, *summary, f'Log {logfile.name}']))
            successful += result.returncode == 0
        except OSError as error:
            report(f'{label}\n{error}')
    action = 'submitted to Slurm' if sbatch else 'rendered all four images'
    return f'{successful}/{len(jobs)} runs {action}. Logs in {logdir}'


class _QAJobSignals(QtCore.QObject):
    progress = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal(str)


class _QAJobTask(QtCore.QRunnable):
    def __init__(self, jobs, qa_root):
        super().__init__()
        self.jobs = jobs
        self.qa_root = qa_root
        self.signals = _QAJobSignals()

    def run(self):
        try:
            result = _run_qa_jobs(self.jobs, self.qa_root, self.signals.progress.emit)
        except (OSError, RuntimeError, ValueError) as error:
            result = f'QA submission failed: {error}'
        self.signals.finished.emit(result)


class AnalysisQADialog(QtWidgets.QDialog):
    """Choose subjects and render QA for each run of the selected task."""

    def __init__(self, project_window, script):
        super().__init__(project_window)
        self.bids_project = project_window.bids_project
        self.script = Path(script).absolute()
        spec, self.script_hash = load_qa_script(self.script)
        self.qa_root = qa_output_root(self.bids_project.bids_root, spec.project).absolute()
        self.selected_subjects = set()
        self.job_task = None
        self.setWindowTitle('Gen QA Imgs')
        self.resize(650, 380)

        layout = QVBoxLayout(self)
        for value in (str(self.script), str(self.qa_root)):
            label = QLabel(value)
            label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)

        options = QHBoxLayout()
        options.addWidget(QLabel('Task'))
        self.b_task = QComboBox()
        self.b_task.addItem('Select a task', None)
        tasks = project_window.get_available_task_names()
        script_task = self.script.stem.split('_', 1)[0].casefold()
        for task in tasks:
            self.b_task.addItem(task, task)
            if task.casefold() == script_task:
                self.b_task.setCurrentIndex(self.b_task.count() - 1)
        if len(tasks) == 1:
            self.b_task.setCurrentIndex(1)
        self.b_task.currentIndexChanged.connect(self._task_changed)
        options.addWidget(self.b_task)
        self.b_select_subjects = QPushButton('Select Subjects')
        self.b_select_subjects.clicked.connect(self.select_subjects)
        options.addWidget(self.b_select_subjects)
        options.addStretch(1)
        layout.addLayout(options)

        self.l_selection = QLabel()
        self.l_status = QLabel()
        self.l_status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.l_status.setWordWrap(True)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.l_selection)
        layout.addWidget(self.log)
        layout.addWidget(self.l_status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.b_submit = QPushButton('Generate Selected')
        self.b_submit.clicked.connect(self.submit)
        self.b_close = QPushButton('Close')
        self.b_close.clicked.connect(self.close)
        buttons.addWidget(self.b_submit)
        buttons.addWidget(self.b_close)
        layout.addLayout(buttons)
        self._task_changed()

    def _datasets(self):
        task = self.b_task.currentData()
        return [row for row in collect_task_datasets(self.bids_project, task)
                if not getattr(row[2], 'is_emptyroom', False)]

    def _task_changed(self):
        self.selected_subjects = {subject for subject, _, _ in self._datasets()}
        self._update_selection()

    def _selected_datasets(self):
        return [row for row in self._datasets() if row[0] in self.selected_subjects]

    def _update_selection(self):
        self.b_select_subjects.setEnabled(bool(self._datasets()))
        count = len(self._selected_datasets())
        self.l_selection.setText(
            f'Subjects selected: {len(self.selected_subjects)}   MEG runs: {count}'
        )
        self.b_submit.setEnabled(count > 0)

    def select_subjects(self):
        subjects = sorted({subject for subject, _, _ in self._datasets()}, key=_natural_key)
        dialog = SubjectSelectionDialog(subjects, self.selected_subjects, parent=self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.selected_subjects = set(dialog.get_selected_subjects())
            self._update_selection()

    def submit(self):
        if self.job_task is not None:
            return
        jobs = []
        try:
            if git_blob_hash(self.script) != self.script_hash:
                raise ValueError('The processing script changed. Select it again.')
            for _, info, dataset in self._selected_datasets():
                mri = getattr(info, 'mri', None)
                subjects_dir = getattr(info, 'subjects_dir', None) or (
                    Path(self.bids_project.bids_root) / 'derivatives' / 'freesurfer' / 'subjects'
                )
                command = build_qa_command(
                    self.script, self.script_hash, dataset.rel_path, subjects_dir,
                    mri if mri != 'Multiple' else None,
                )
                jobs.append((dataset.fname, command))
        except (OSError, ValueError, TypeError) as error:
            self.l_status.setText(str(error))
            return
        if not jobs:
            return
        self.log.clear()
        self.l_status.setText(f'Preparing {len(jobs)} QA jobs…')
        for widget in (self.b_task, self.b_select_subjects, self.b_submit, self.b_close):
            widget.setEnabled(False)
        self.job_task = _QAJobTask(jobs, self.qa_root)
        self.job_task.signals.progress.connect(self.log.appendPlainText)
        self.job_task.signals.finished.connect(self._finished)
        QtCore.QThreadPool.globalInstance().start(self.job_task)

    def _finished(self, status):
        self.job_task = None
        self.l_status.setText(status)
        self.b_task.setEnabled(True)
        self.b_close.setEnabled(True)
        self._update_selection()

    def reject(self):
        if self.job_task is None:
            super().reject()


def _natural_key(value):
    """Return a stable, human-friendly sorting key for BIDS labels."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', str(value))]


def _dataset_run(dataset):
    """Return a display run label from a project MEG dataset."""
    try:
        from mne_bids import get_bids_path_from_fname

        run = get_bids_path_from_fname(str(dataset.rel_path), check=False).run
    except (AttributeError, TypeError, ValueError):
        run = None
    return 'No run' if run in (None, '') else f'run-{run}'


class RotatedSubjectLabel(QWidget):
    """Compact BIDS subject heading painted at exactly 45 degrees."""

    angle = 45

    def __init__(self, text, parent=None):
        super().__init__(parent)
        self.text = str(text)
        self.setToolTip(self.text)
        self.setAccessibleName(self.text)
        self.setMinimumHeight(90)

    def sizeHint(self):
        metrics = QtGui.QFontMetrics(self.font())
        rect = metrics.boundingRect(self.text)
        radians = math.radians(self.angle)
        width = abs(rect.width() * math.cos(radians)) + abs(rect.height() * math.sin(radians))
        height = abs(rect.width() * math.sin(radians)) + abs(rect.height() * math.cos(radians))
        return QtCore.QSize(max(36, int(width) + 12), max(90, int(height) + 12))

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        render_hints = getattr(QtGui.QPainter, 'RenderHint', QtGui.QPainter)
        painter.setRenderHint(render_hints.Antialiasing)
        painter.translate(7, self.height() - 7)
        painter.rotate(-self.angle)
        painter.drawText(0, 0, self.text)


class DerivativeIndicator(QWidget):
    """Green valid-output marker or red, slashed unavailable marker."""

    def __init__(self, present, tooltip='', parent=None):
        super().__init__(parent)
        self.present = bool(present)
        self.setToolTip(tooltip)
        self.setAccessibleName('present' if self.present else 'missing or invalid')
        self.setMinimumSize(18, 18)
        self.setMaximumHeight(28)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        render_hints = getattr(QtGui.QPainter, 'RenderHint', QtGui.QPainter)
        painter.setRenderHint(render_hints.Antialiasing)
        rect = self.rect().adjusted(2, 2, -2, -2)
        color = QtGui.QColor('#2ca02c' if self.present else '#d62728')
        painter.fillRect(rect, color)
        painter.setPen(QtGui.QPen(QtGui.QColor('#1b1b1b'), 1))
        painter.drawRect(rect)
        if not self.present:
            painter.setPen(QtGui.QPen(QtGui.QColor('white'), 2))
            painter.drawLine(rect.bottomLeft(), rect.topRight())


class PendingDerivativeIndicator(QWidget):
    """Neutral marker shown while a derivative evaluation is queued."""

    present = False

    def __init__(self, tooltip='', parent=None):
        super().__init__(parent)
        self.setToolTip(tooltip)
        self.setAccessibleName('evaluation pending')
        self.setMinimumSize(18, 18)
        self.setMaximumHeight(28)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        rect = self.rect().adjusted(2, 2, -2, -2)
        painter.fillRect(rect, QtGui.QColor('#9e9e9e'))
        painter.setPen(QtGui.QPen(QtGui.QColor('#555555'), 1))
        painter.drawRect(rect)


class DerivativeFailureButton(QtWidgets.QAbstractButton):
    """Clickable version of the first failed derivative indicator."""

    present = False
    emphasis_width = 4

    def __init__(self, tooltip='', parent=None):
        super().__init__(parent)
        self.setToolTip(tooltip)
        self.setAccessibleName('first missing or invalid derivative; click to review error')
        self.setMinimumSize(22, 22)
        self.setMaximumHeight(30)
        cursor_shape = getattr(QtCore.Qt, 'CursorShape', QtCore.Qt)
        self.setCursor(cursor_shape.PointingHandCursor)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        render_hints = getattr(QtGui.QPainter, 'RenderHint', QtGui.QPainter)
        painter.setRenderHint(render_hints.Antialiasing)
        rect = self.rect().adjusted(3, 3, -3, -3)
        painter.fillRect(rect, QtGui.QColor('#e00000'))
        pen_color = '#111111' if not self.hasFocus() else '#f5c542'
        painter.setPen(QtGui.QPen(QtGui.QColor(pen_color), self.emphasis_width))
        painter.drawRect(rect)
        painter.setPen(QtGui.QPen(QtGui.QColor('white'), 3))
        painter.drawLine(rect.bottomLeft(), rect.topRight())


class _ProcReviewEvaluationSignals(QtCore.QObject):
    """Signals emitted by one background derivative evaluation."""

    finished = QtCore.pyqtSignal(int, str, object, object)


class _ProcReviewEvaluationTask(QtCore.QRunnable):
    """Evaluate one dataset without blocking the Qt event loop."""

    def __init__(self, generation, key, spec, dataset):
        super().__init__()
        self.generation = generation
        self.key = key
        self.spec = spec
        self.dataset = dataset
        self.signals = _ProcReviewEvaluationSignals()

    @QtCore.pyqtSlot()
    def run(self):
        try:
            evaluated = evaluate_dataset(self.spec, self.dataset)
            error = None
        except Exception as exc:
            evaluated = ()
            error = exc
        self.signals.finished.emit(
            self.generation, self.key, evaluated, error
        )


class ProcessingFailureDialog(QtWidgets.QDialog):
    """Scrollable display of an error attributed to a failed derivative."""

    def __init__(self, subject, task, run, artifact, status, report, parent=None):
        super().__init__(parent)
        self.report = report
        self.setWindowTitle(f'Processing failure: {subject} {run}')
        self.resize(800, 520)
        layout = QVBoxLayout(self)
        heading = QLabel(
            f'Subject: {subject}    Task: {task}    Run: {run}\n'
            f'First failed derivative: {artifact}    Status: {status}'
        )
        heading.setTextInteractionFlags(
            getattr(QtCore.Qt, 'TextInteractionFlag', QtCore.Qt).TextSelectableByMouse
        )
        layout.addWidget(heading)
        self.error_text = QtWidgets.QPlainTextEdit()
        self.error_text.setReadOnly(True)
        self.error_text.setPlainText(report.display_text)
        layout.addWidget(self.error_text, 1)
        self.b_load_full_log = QPushButton('Load Full Log')
        self.b_load_full_log.setToolTip(
            'Load the full execution log, or the application log if no '
            'execution log is available'
        )
        self.b_load_full_log.clicked.connect(self.load_full_log)
        close_button = QPushButton('Close')
        close_button.clicked.connect(self.accept)
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.b_load_full_log)
        button_layout.addStretch(1)
        button_layout.addWidget(close_button)
        layout.addLayout(button_layout)

    def load_full_log(self):
        """Load the most relevant complete log and reveal its final lines."""
        candidates = (
            getattr(self.report, 'execution_log', None),
            getattr(self.report, 'application_log', None),
        )
        attempted = []
        for candidate in candidates:
            if candidate is None:
                continue
            log_path = Path(candidate)
            attempted.append(log_path)
            try:
                log_text = log_path.read_text(encoding='utf-8', errors='replace')
            except OSError:
                continue
            self.error_text.setPlainText(
                f'Full log: {log_path}\n\n{log_text}'
            )
            QtCore.QTimer.singleShot(0, self._scroll_log_to_bottom)
            return

        if attempted:
            paths = '\n'.join(str(path) for path in attempted)
            message = f'Unable to read the available log file(s):\n{paths}'
        else:
            message = 'No full processing log is available for this failure.'
        self.error_text.setPlainText(message)
        QtCore.QTimer.singleShot(0, self._scroll_log_to_bottom)

    def _scroll_log_to_bottom(self):
        scrollbar = self.error_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())


class ProcReviewDialog(QtWidgets.QDialog):
    """Review ordered derivative completeness across a BIDS project."""

    def __init__(self, project_window, processing_script, parent=None):
        super().__init__(parent or project_window)
        self.project_window = project_window
        self.bids_project = project_window.bids_project
        self.processing_script = str(processing_script)
        self.spec = analyze_processing_script(processing_script)
        available_tasks = project_window.get_available_task_names()
        script_task = Path(self.processing_script).stem.split('_', 1)[0]
        matching_tasks = [
            task for task in available_tasks
            if task.lower() == script_task.lower()
        ]
        if not matching_tasks:
            choices = ', '.join(available_tasks) if available_tasks else '(none)'
            raise ProcessingScriptError(
                f"Script {Path(self.processing_script).name!r} identifies task "
                f"{script_task!r}, which is not present in this BIDS project. "
                f"Available tasks: {choices}"
            )
        self.task = matching_tasks[0]
        self.page = 0
        self.indicators = []
        self.subject_labels = []
        self.subject_buttons = []
        self.path_fields = []
        self.qa_buttons = []
        self.copy_path_buttons = []
        self.copy_load_buttons = []
        self.copy_load_all_buttons = []
        self.focused_subject = None
        self._focus_return_page = 0
        self._clipboard_status_token = 0
        self._evaluation_cache = {}
        self._pending_evaluations = set()
        self._active_evaluation_tasks = {}
        self._scan_generation = 0
        self._filter_scan_pending = False
        self._displayed_dataset_keys = set()
        self._pending_csv_export = None
        self._thread_pool = QtCore.QThreadPool(self)
        self._thread_pool.setMaxThreadCount(1)
        self.setWindowTitle('ProcReview')
        self.resize(900, 650)

        main_layout = QVBoxLayout(self)
        header_layout = QHBoxLayout()
        header_layout.addWidget(QLabel(f'Script: {self.processing_script}'))
        header_layout.addStretch(1)
        self.b_export_csv = QPushButton('Export CSV')
        self.b_export_csv.setToolTip(
            'Export ProcReview results for every project subject'
        )
        header_layout.addWidget(self.b_export_csv)
        main_layout.addLayout(header_layout)
        roots = ', '.join(
            op.join(str(self.bids_project.bids_root), 'derivatives', name)
            for name in self.spec.derivative_names
        )
        self.l_output_roots = QLabel(f'Derivative folders: {roots}')
        self.l_output_roots.setWordWrap(True)
        main_layout.addWidget(self.l_output_roots)

        controls = QHBoxLayout()
        self.l_task = QLabel(f'Task: {self.task}')
        controls.addWidget(self.l_task)
        self.l_overview_run = QLabel('Overview run')
        controls.addWidget(self.l_overview_run)
        self.b_run = QComboBox()
        controls.addWidget(self.b_run)
        controls.addWidget(QLabel('Subjects/page'))
        self.b_subjects_per_page = QLineEdit('10')
        self.b_subjects_per_page.setValidator(QtGui.QIntValidator(1, 999, self))
        self.b_subjects_per_page.setMaximumWidth(55)
        controls.addWidget(self.b_subjects_per_page)
        self.b_hide_no_task = QCheckBox('Hide No-Task Subjects')
        controls.addWidget(self.b_hide_no_task)
        self.b_hide_successful = QCheckBox('Hide Successful Subjects')
        self.b_hide_successful.setToolTip(
            'Hide subjects completed through all visible runs, or filter by '
            'the first failed processing step selected at right'
        )
        controls.addWidget(self.b_hide_successful)
        controls.addWidget(QLabel('Failure step'))
        self.b_failure_step = QComboBox()
        self.b_failure_step.addItem('Any Incomplete Step', None)
        for offset, request in enumerate(self.spec.outputs):
            self.b_failure_step.addItem(request.label, offset)
        self.b_failure_step.setToolTip(
            'When successful-subject filtering is enabled, retain subjects '
            'whose earliest failure is at this processing step'
        )
        self.b_failure_step.setEnabled(False)
        controls.addWidget(self.b_failure_step)
        controls.addStretch(1)
        main_layout.addLayout(controls)

        focus_controls = QHBoxLayout()
        self.l_focused_subject = QLabel('')
        self.l_subject_run = QLabel('Subject run')
        self.b_subject_run = QComboBox()
        self.b_show_all = QPushButton('Show All Subjects')
        self.b_show_all.setToolTip('Return to the subject overview')
        focus_controls.addWidget(self.l_focused_subject)
        focus_controls.addWidget(self.l_subject_run)
        focus_controls.addWidget(self.b_subject_run)
        focus_controls.addStretch(1)
        focus_controls.addWidget(self.b_show_all)
        main_layout.addLayout(focus_controls)
        self._set_focus_controls_visible(False)

        self.l_scan_status = QLabel('')
        main_layout.addWidget(self.l_scan_status)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        main_layout.addWidget(self.scroll, 1)

        navigation = QHBoxLayout()
        self.b_prev = QPushButton('Prev')
        self.b_next = QPushButton('Next')
        self.b_refresh = QPushButton('Refresh')
        self.l_page = QLabel('0 / 0')
        navigation.addWidget(self.b_prev)
        navigation.addWidget(self.b_next)
        navigation.addWidget(self.l_page)
        navigation.addStretch(1)
        navigation.addWidget(self.b_refresh)
        main_layout.addLayout(navigation)

        self.b_run.currentIndexChanged.connect(self._reset_and_refresh)
        self.b_hide_no_task.toggled.connect(self._reset_and_refresh)
        self.b_hide_successful.toggled.connect(self._success_filter_changed)
        self.b_failure_step.currentIndexChanged.connect(
            self._success_filter_changed
        )
        self.b_subjects_per_page.editingFinished.connect(self._reset_and_refresh)
        self.b_prev.clicked.connect(self.previous_page)
        self.b_next.clicked.connect(self.next_page)
        self.b_refresh.clicked.connect(self.rescan)
        self.b_subject_run.currentIndexChanged.connect(
            lambda index: self.refresh()
        )
        self.b_show_all.clicked.connect(self._clear_subject_focus)
        self.b_export_csv.clicked.connect(self.export_csv)
        self._populate_runs()

    def _set_focus_controls_visible(self, visible):
        for widget in (
            self.l_focused_subject,
            self.l_subject_run,
            self.b_subject_run,
            self.b_show_all,
        ):
            widget.setVisible(visible)

    def _populate_runs(self):
        runs = {
            _dataset_run(dataset)
            for info in self.bids_project.subjects.values()
            for dataset in info.meg_list
            if dataset.task == self.task
        }
        self.b_run.blockSignals(True)
        self.b_run.clear()
        self.b_run.addItem('All')
        self.b_run.addItems(sorted(runs, key=_natural_key))
        self.b_run.blockSignals(False)
        self._reset_and_refresh()

    def _page_size(self):
        try:
            return max(1, int(self.b_subjects_per_page.text()))
        except ValueError:
            self.b_subjects_per_page.setText('10')
            return 10

    @staticmethod
    def _dataset_key(dataset):
        return str(Path(dataset.rel_path).expanduser().resolve(strict=False))

    def _base_subjects(self):
        subjects = sorted(self.bids_project.subjects, key=_natural_key)
        if self.b_hide_no_task.isChecked():
            subjects = [
                subject for subject in subjects
                if any(dataset.task == self.task
                       for dataset in self.bids_project.subjects[subject].meg_list)
            ]
        return subjects

    def _subjects(self):
        subjects = self._base_subjects()
        if (
            not self.b_hide_successful.isChecked()
            or self._filter_scan_pending
        ):
            return subjects
        return [
            subject for subject in subjects
            if self._subject_matches_success_filter(subject)
        ]

    def _datasets(self, subject):
        selected_run = self.b_run.currentText()
        datasets = self._subject_datasets(subject)
        if selected_run != 'All':
            datasets = [dataset for dataset in datasets
                        if _dataset_run(dataset) == selected_run]
        return datasets

    def _subject_datasets(self, subject):
        datasets = [
            dataset
            for dataset in self.bids_project.subjects[subject].meg_list
            if dataset.task == self.task
        ]
        return sorted(
            datasets,
            key=lambda dataset: (
                _natural_key(_dataset_run(dataset)), str(dataset.rel_path)
            ),
        )

    def _focused_dataset(self):
        key = self.b_subject_run.currentData()
        if key is None or self.focused_subject is None:
            return None
        return next(
            (
                dataset
                for dataset in self._subject_datasets(self.focused_subject)
                if self._dataset_key(dataset) == key
            ),
            None,
        )

    @staticmethod
    def _focused_run_label(dataset, include_session=False):
        run = _dataset_run(dataset)
        if not include_session:
            return run
        path = Path(dataset.rel_path)
        session = next(
            (part for part in path.parts if part.startswith('ses-')),
            None,
        )
        return f'{session}: {run}' if session is not None else f'{run}: {path.name}'

    def _populate_subject_runs(self):
        datasets = (
            self._subject_datasets(self.focused_subject)
            if self.focused_subject is not None else []
        )
        run_counts = {}
        for dataset in datasets:
            run = _dataset_run(dataset)
            run_counts[run] = run_counts.get(run, 0) + 1
        duplicate_runs = {run for run, count in run_counts.items() if count > 1}
        labels = [
            self._focused_run_label(
                dataset,
                include_session=_dataset_run(dataset) in duplicate_runs,
            )
            for dataset in datasets
        ]
        label_counts = {}
        for label in labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        preferred_run = self.b_run.currentText()
        preferred_index = 0
        preferred_found = False
        self.b_subject_run.blockSignals(True)
        self.b_subject_run.clear()
        for index, (dataset, label) in enumerate(zip(datasets, labels)):
            if label_counts[label] > 1:
                label = f'{label}: {Path(dataset.rel_path).name}'
            self.b_subject_run.addItem(
                label,
                self._dataset_key(dataset),
            )
            if not preferred_found and _dataset_run(dataset) == preferred_run:
                preferred_index = index
                preferred_found = True
        if datasets:
            self.b_subject_run.setCurrentIndex(preferred_index)
        self.b_subject_run.blockSignals(False)

    def _toggle_subject_focus(self, subject):
        if self.focused_subject == subject:
            self._clear_subject_focus()
            return
        self._focus_return_page = self.page
        self.focused_subject = subject
        self.l_focused_subject.setText(f'Subject: {subject}')
        self._populate_subject_runs()
        self._set_focus_controls_visible(True)
        self.refresh()

    def _clear_subject_focus(self):
        self.focused_subject = None
        self.page = self._focus_return_page
        self.b_subject_run.blockSignals(True)
        self.b_subject_run.clear()
        self.b_subject_run.blockSignals(False)
        self._set_focus_controls_visible(False)
        self.refresh()

    def _dataset_first_failure(self, dataset):
        cached = self._evaluation_cache.get(self._dataset_key(dataset))
        if cached is None:
            return None
        evaluated_items, error = cached
        if error is not None:
            return 0
        for offset in range(len(self.spec.outputs)):
            if offset >= len(evaluated_items):
                return offset
            if not evaluated_items[offset].record.exists:
                return offset
        return None

    def _subject_first_failure(self, subject):
        failures = [
            self._dataset_first_failure(dataset)
            for dataset in self._datasets(subject)
        ]
        failures = [failure for failure in failures if failure is not None]
        return min(failures) if failures else None

    def _subject_matches_success_filter(self, subject):
        datasets = self._datasets(subject)
        if not datasets:
            return True
        first_failure = self._subject_first_failure(subject)
        selected_step = self.b_failure_step.currentData()
        if selected_step is None:
            return first_failure is not None
        return first_failure == int(selected_step)

    def _reset_and_refresh(self, *args):
        self.page = 0
        self.refresh()

    def _success_filter_changed(self, *args):
        self.b_failure_step.setEnabled(self.b_hide_successful.isChecked())
        self.page = 0
        self.refresh()

    def _queue_evaluation(self, dataset, priority=0):
        key = self._dataset_key(dataset)
        if key in self._evaluation_cache or key in self._pending_evaluations:
            return
        self._pending_evaluations.add(key)
        task = _ProcReviewEvaluationTask(
            self._scan_generation,
            key,
            self.spec,
            dataset.rel_path,
        )
        task.signals.finished.connect(self._evaluation_finished)
        self._active_evaluation_tasks[(self._scan_generation, key)] = task
        self._thread_pool.start(task, priority)

    def _required_filter_datasets(self):
        datasets = {}
        for subject in self._base_subjects():
            for dataset in self._datasets(subject):
                datasets[self._dataset_key(dataset)] = dataset
        return datasets

    def _update_filter_scan(self):
        if not self.b_hide_successful.isChecked():
            self._filter_scan_pending = False
            return
        required = self._required_filter_datasets()
        missing = [
            dataset for key, dataset in required.items()
            if key not in self._evaluation_cache
        ]
        self._filter_scan_pending = bool(missing)
        for dataset in missing:
            self._queue_evaluation(dataset, priority=0)

    def _prefetch_page_window(self, subjects):
        page_size = self._page_size()
        start = self.page * page_size
        current_end = start + page_size
        prefetch_end = start + (4 * page_size)
        for offset, subject in enumerate(subjects[start:prefetch_end], start=start):
            priority = 2 if offset < current_end else 1
            for dataset in self._datasets(subject):
                self._queue_evaluation(dataset, priority=priority)

    def _current_page_is_cached(self):
        return all(
            key in self._evaluation_cache
            for key in self._displayed_dataset_keys
        )

    def _update_scan_status(self):
        if self._pending_csv_export is not None:
            required = self._pending_csv_export['required_keys']
            complete = sum(key in self._evaluation_cache for key in required)
            self.l_scan_status.setText(
                f'Preparing CSV export: {complete} / {len(required)}'
            )
        elif self._filter_scan_pending:
            required = self._required_filter_datasets()
            complete = sum(
                key in self._evaluation_cache for key in required
            )
            self.l_scan_status.setText(
                f'Scanning for subject filter: {complete} / {len(required)}'
            )
        elif self._pending_evaluations:
            self.l_scan_status.setText(
                f'Prefetching {len(self._pending_evaluations)} dataset(s)…'
            )
        else:
            self.l_scan_status.setText(
                f'Ready — {len(self._evaluation_cache)} dataset(s) cached'
            )

    def _evaluation_finished(self, generation, key, evaluated_items, error):
        self._active_evaluation_tasks.pop((generation, key), None)
        if generation != self._scan_generation:
            return
        self._pending_evaluations.discard(key)
        self._evaluation_cache[key] = (tuple(evaluated_items), error)
        self._finish_csv_export_if_ready()
        filter_was_pending = self._filter_scan_pending
        self._update_filter_scan()
        if filter_was_pending and not self._filter_scan_pending:
            self.page = 0
            self.refresh()
            return
        if key in self._displayed_dataset_keys and self._current_page_is_cached():
            self.refresh()
            return
        self._update_scan_status()

    def rescan(self):
        self._scan_generation += 1
        self._thread_pool.clear()
        self._active_evaluation_tasks.clear()
        self._evaluation_cache.clear()
        self._pending_evaluations.clear()
        self.page = 0
        self.refresh()

    @staticmethod
    def _csv_absolute_path(path):
        """Return a lexical absolute path suitable for a CSV cell."""
        return str(Path(os.path.abspath(Path(path).expanduser())))

    def _csv_mri_path(self, subject_info):
        mri_path = getattr(subject_info, 'mri', None)
        if mri_path in (None, 'Multiple'):
            return 'FAIL'
        try:
            return self._csv_absolute_path(os.fspath(mri_path))
        except (TypeError, ValueError):
            return 'FAIL'

    @staticmethod
    def _csv_fids_status(subject_info):
        return (
            'PASS'
            if getattr(subject_info, 'mri_json_qa', None) == 'GOOD'
            else 'FAIL'
        )

    @staticmethod
    def _csv_freesurfer_status(subject_info):
        fs_recon = getattr(subject_info, 'fs_recon', {})
        return 'PASS' if fs_recon.get('fs_success') is True else 'FAIL'

    def _csv_step_headers(self):
        """Return unique column names while preserving processing-step order."""
        counts = {}
        headers = []
        for request in self.spec.outputs:
            label = request.label
            counts[label] = counts.get(label, 0) + 1
            occurrence = counts[label]
            headers.append(
                label if occurrence == 1 else f'{label} ({occurrence})'
            )
        return headers

    def _csv_export_rows(self, selected_run):
        """Capture subject/dataset rows without applying display filters."""
        rows = []
        subjects = sorted(self.bids_project.subjects, key=_natural_key)
        for subject in subjects:
            datasets = self._subject_datasets(subject)
            if selected_run != 'All':
                datasets = [
                    dataset for dataset in datasets
                    if _dataset_run(dataset) == selected_run
                ]
            if datasets:
                rows.extend(
                    (subject, dataset, _dataset_run(dataset))
                    for dataset in datasets
                )
            else:
                run = '' if selected_run == 'All' else selected_run
                rows.append((subject, None, run))
        return rows

    def export_csv(self):
        """Choose a destination and export project-wide ProcReview results."""
        default_path = Path(self.bids_project.bids_root) / (
            f'{self.task}_ProcReview.csv'
        )
        output_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            'Export ProcReview CSV',
            str(default_path),
            'CSV files (*.csv)',
        )
        if not output_path:
            return
        output_path = Path(output_path).expanduser()
        if not output_path.suffix:
            output_path = output_path.with_suffix('.csv')

        selected_run = self.b_run.currentText()
        rows = self._csv_export_rows(selected_run)
        required_datasets = {
            self._dataset_key(dataset): dataset
            for _, dataset, _ in rows
            if dataset is not None
        }
        self._pending_csv_export = {
            'path': output_path,
            'rows': rows,
            'required_keys': tuple(required_datasets),
        }
        self.b_export_csv.setEnabled(False)
        self.b_refresh.setEnabled(False)
        self.b_run.setEnabled(False)
        for dataset in required_datasets.values():
            self._queue_evaluation(dataset, priority=3)
        self._update_scan_status()
        self._finish_csv_export_if_ready()

    def _csv_processing_values(self, dataset):
        if dataset is None:
            return ['FAIL'] * len(self.spec.outputs)
        cached = self._evaluation_cache.get(self._dataset_key(dataset))
        if cached is None:
            return ['FAIL'] * len(self.spec.outputs)
        evaluated_items, error = cached
        if error is not None:
            return ['FAIL'] * len(self.spec.outputs)
        values = []
        for offset in range(len(self.spec.outputs)):
            if offset >= len(evaluated_items):
                values.append('FAIL')
                continue
            evaluated = evaluated_items[offset]
            values.append(
                artifact_copy_text(evaluated.record)
                if evaluated.record.exists else 'FAIL'
            )
        return values

    def _write_csv_export(self, export):
        header = [
            'Subject ID', 'MRI Path', 'FIDS Valid', 'MEG Path',
            'Freesurfer', 'Run', *self._csv_step_headers(),
        ]
        with export['path'].open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for subject, dataset, run in export['rows']:
                subject_info = self.bids_project.subjects[subject]
                meg_path = (
                    self._csv_absolute_path(dataset.rel_path)
                    if dataset is not None else 'FAIL'
                )
                writer.writerow([
                    subject,
                    self._csv_mri_path(subject_info),
                    self._csv_fids_status(subject_info),
                    meg_path,
                    self._csv_freesurfer_status(subject_info),
                    run,
                    *self._csv_processing_values(dataset),
                ])

    def _finish_csv_export_if_ready(self):
        export = self._pending_csv_export
        if export is None:
            return False
        if any(
            key not in self._evaluation_cache
            for key in export['required_keys']
        ):
            self._update_scan_status()
            return False

        self._pending_csv_export = None
        self.b_export_csv.setEnabled(True)
        self.b_refresh.setEnabled(True)
        self.b_run.setEnabled(True)
        try:
            self._write_csv_export(export)
        except (OSError, UnicodeError, csv.Error) as error:
            QMessageBox.warning(
                self,
                'CSV Export Failed',
                f'Could not write {export["path"]}:\n{error}',
            )
        else:
            QMessageBox.information(
                self,
                'CSV Export Complete',
                f'Wrote ProcReview results to:\n{export["path"]}',
            )
        self._update_scan_status()
        return True

    def previous_page(self):
        if self.page > 0:
            self.page -= 1
            self.refresh()

    def next_page(self):
        total_pages = self._total_pages()
        if self.page + 1 < total_pages:
            self.page += 1
            self.refresh()

    def _total_pages(self):
        count = len(self._subjects())
        return math.ceil(count / self._page_size()) if count else 0

    def closeEvent(self, event):
        self._pending_csv_export = None
        self._scan_generation += 1
        self._thread_pool.clear()
        self._thread_pool.waitForDone(1000)
        self._active_evaluation_tasks.clear()
        super().closeEvent(event)

    def _tooltip(self, subject, dataset, evaluated=None, error=None):
        run = _dataset_run(dataset) if dataset is not None else 'unavailable'
        lines = [f'Subject: {subject}', f'Task: {self.task}', f'Run: {run}']
        if evaluated is not None:
            record = evaluated.record
            lines.extend([f'Artifact: {evaluated.request.label}',
                          f'Status: {record.status}', f'Path: {record.path}'])
            if record.component_paths:
                lines.append('Components: ' + ', '.join(map(str, record.component_paths)))
            lines.extend(record.validation_errors)
        elif error:
            lines.extend(['Status: unavailable', str(error)])
        return '\n'.join(lines)

    def _derivative_relative_path(self, path):
        path = Path(path)
        root = Path(self.bids_project.bids_root)
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = None
        if relative is not None and relative.parts[:1] == ('derivatives',):
            return str(relative)
        try:
            derivative_index = path.parts.index('derivatives')
        except ValueError:
            return str(path)
        return str(Path(*path.parts[derivative_index:]))

    def _artifact_path_text(self, evaluated, pending=False, error=None):
        if pending:
            return 'Evaluation pending'
        if evaluated is None:
            return f'Unavailable: {error}' if error else 'Unavailable'
        record = evaluated.record
        paths = record.component_paths or (record.path,)
        return '\n'.join(self._derivative_relative_path(path) for path in paths)

    @staticmethod
    def _compact_indicator(indicator):
        indicator.setFixedSize(16, 16)
        return indicator

    def _evaluation_display(self, subject, dataset):
        error = None
        evaluated_items = ()
        pending = False
        if dataset is not None:
            cached = self._evaluation_cache.get(self._dataset_key(dataset))
            if cached is None:
                pending = True
            else:
                evaluated_items, error = cached
        if dataset is None or pending:
            first_failure = None
        else:
            first_failure = next(
                (
                    offset for offset in range(len(self.spec.outputs))
                    if (
                        offset >= len(evaluated_items)
                        or not evaluated_items[offset].record.exists
                    )
                ),
                0 if error is not None else None,
            )
        return evaluated_items, error, pending, first_failure

    def _make_indicator(
        self, subject, dataset, request, evaluated, error, pending,
        first_failure, offset, compact=False,
    ):
        present = evaluated is not None and evaluated.record.exists
        if pending:
            tooltip = self._tooltip(
                subject, dataset, error='Evaluation pending'
            )
            indicator = PendingDerivativeIndicator(tooltip)
        else:
            tooltip = self._tooltip(
                subject,
                dataset,
                evaluated=evaluated,
                error=error or 'No matching dataset',
            )
            if offset == first_failure:
                indicator = DerivativeFailureButton(
                    tooltip + '\nClick to review the logged error.'
                )
                status = (
                    evaluated.record.status
                    if evaluated is not None else 'unavailable'
                )
                indicator.clicked.connect(
                    lambda checked=False, subject=subject, dataset=dataset,
                    request=request, status=status:
                    self._show_processing_failure(
                        subject, dataset, request, status
                    )
                )
            else:
                indicator = DerivativeIndicator(present, tooltip)
        return self._compact_indicator(indicator) if compact else indicator

    def _show_processing_failure(self, subject, dataset, request, status):
        matching_count = sum(
            item.task == self.task
            for item in self.bids_project.subjects[subject].meg_list
        )
        report = find_processing_failure(
            self.spec,
            dataset.rel_path,
            allow_legacy_fallback=matching_count == 1,
        )
        self.failure_dialog = ProcessingFailureDialog(
            subject,
            self.task,
            _dataset_run(dataset),
            request.label,
            status,
            report,
            parent=self,
        )
        self.failure_dialog.exec()

    def _replace_scroll_content(self, content):
        old_content = self.scroll.takeWidget()
        if old_content is not None:
            old_content.deleteLater()
        self.scroll.setWidget(content)

    def _copy_to_clipboard(self, text, message):
        QApplication.clipboard().setText(text)
        self._clipboard_status_token += 1
        token = self._clipboard_status_token
        self.l_scan_status.setText(message)

        def restore_status():
            if token == self._clipboard_status_token:
                self._update_scan_status()

        QTimer.singleShot(1800, restore_status)

    def _copy_artifact_path(self, evaluated):
        self._copy_to_clipboard(
            artifact_copy_text(evaluated.record),
            'Copied path',
        )

    def _copy_artifact_load(self, offset, evaluated):
        variable = None
        if offset < len(self.spec.debug_steps):
            variable = self.spec.debug_steps[offset].variable
        try:
            statement = artifact_load_statement(
                evaluated.request,
                evaluated.record,
                variable=variable,
            )
        except ValueError as error:
            QMessageBox.warning(self, 'Copy Load Unavailable', str(error))
            return
        self._copy_to_clipboard(statement, 'Copied load command')

    def _copy_artifact_load_all(self, offset, dataset, evaluated_items):
        subject_info = self.bids_project.subjects[self.focused_subject]
        try:
            mri_path = get_datproc_mri(subject_info)
        except ValueError:
            mri_path = None
        subjects_dir = getattr(subject_info, 'subjects_dir', None)
        try:
            script = build_debug_script(
                self.spec,
                dataset.rel_path,
                offset,
                tuple(evaluated_items),
                mri_path=mri_path,
                subjects_dir=subjects_dir,
            )
        except Exception as error:
            QMessageBox.warning(
                self,
                'Copy Load All Unavailable',
                f'Could not generate the debug script: {error}',
            )
            return
        message = (
            'Copied debug script'
            if script.isolated
            else 'Copied full-script fallback (not isolated)'
        )
        self._copy_to_clipboard(script.text, message)

    def _refresh_focused_subject(self):
        subject = self.focused_subject
        dataset = self._focused_dataset()
        self.indicators = []
        self.subject_labels = []
        self.subject_buttons = []
        self.path_fields = []
        self.qa_buttons = []
        self.copy_path_buttons = []
        self.copy_load_buttons = []
        self.copy_load_all_buttons = []
        self._displayed_dataset_keys = set()
        if dataset is not None:
            key = self._dataset_key(dataset)
            self._displayed_dataset_keys.add(key)
            self._queue_evaluation(dataset, priority=2)

        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)

        subject_button = QPushButton(subject)
        subject_button.setToolTip('Click to return to all subjects')
        subject_button.clicked.connect(
            lambda checked=False, subject=subject:
            self._toggle_subject_focus(subject)
        )
        self.subject_buttons.append(subject_button)
        grid.addWidget(subject_button, 0, 0, 1, 7)
        grid.addWidget(QLabel('Processing step'), 1, 0)
        grid.addWidget(QLabel('Status'), 1, 1)
        grid.addWidget(QLabel('Output path'), 1, 2)
        grid.addWidget(QLabel('CP'), 1, 3)
        grid.addWidget(QLabel('CL'), 1, 4)
        grid.addWidget(QLabel('CLA'), 1, 5)
        grid.addWidget(QLabel('Q/A'), 1, 6)

        evaluated_items, error, pending, first_failure = (
            self._evaluation_display(subject, dataset)
        )
        no_wrap = getattr(
            QtWidgets.QPlainTextEdit,
            'LineWrapMode',
            QtWidgets.QPlainTextEdit,
        ).NoWrap
        for offset, request in enumerate(self.spec.outputs):
            row = offset + 2
            evaluated = (
                evaluated_items[offset]
                if offset < len(evaluated_items) else None
            )
            name = QLabel(request.label)
            name.setToolTip(request.label)
            grid.addWidget(name, row, 0)

            indicator = self._make_indicator(
                subject,
                dataset,
                request,
                evaluated,
                error,
                pending,
                first_failure,
                offset,
                compact=True,
            )
            self.indicators.append(indicator)
            alignment = getattr(QtCore.Qt, 'AlignmentFlag', QtCore.Qt)
            grid.addWidget(indicator, row, 1, alignment.AlignLeft)

            path_text = self._artifact_path_text(
                evaluated, pending=pending, error=error
            )
            path_field = QtWidgets.QPlainTextEdit()
            path_field.setReadOnly(True)
            path_field.setLineWrapMode(no_wrap)
            path_field.setPlainText(path_text)
            path_field.setToolTip(path_text)
            path_field.setAccessibleName(f'{request.label} output path')
            scrollbar_policy = getattr(
                QtCore.Qt, 'ScrollBarPolicy', QtCore.Qt
            )
            path_field.setHorizontalScrollBarPolicy(
                scrollbar_policy.ScrollBarAsNeeded
            )
            path_field.setVerticalScrollBarPolicy(
                scrollbar_policy.ScrollBarAsNeeded
            )
            path_count = max(1, path_text.count('\n') + 1)
            path_field.setFixedHeight(min(100, 42 + (path_count - 1) * 18))
            self.path_fields.append(path_field)
            grid.addWidget(path_field, row, 2)

            cp_button = QPushButton('CP')
            cp_button.setFixedWidth(34)
            cp_button.setToolTip('Copy Path')
            cp_button.setEnabled(evaluated is not None)
            if evaluated is not None:
                cp_button.clicked.connect(
                    lambda checked=False, evaluated=evaluated:
                    self._copy_artifact_path(evaluated)
                )
            self.copy_path_buttons.append(cp_button)
            grid.addWidget(cp_button, row, 3)

            cl_button = QPushButton('CL')
            cl_button.setFixedWidth(34)
            cl_button.setToolTip('Copy Load')
            cl_button.setEnabled(evaluated is not None)
            if evaluated is not None:
                cl_button.clicked.connect(
                    lambda checked=False, offset=offset, evaluated=evaluated:
                    self._copy_artifact_load(offset, evaluated)
                )
            self.copy_load_buttons.append(cl_button)
            grid.addWidget(cl_button, row, 4)

            cla_button = QPushButton('CLA')
            cla_button.setFixedWidth(42)
            cla_button.setToolTip('Copy Load All')
            cla_button.setEnabled(dataset is not None and evaluated is not None)
            if dataset is not None and evaluated is not None:
                cla_button.clicked.connect(
                    lambda checked=False, offset=offset, dataset=dataset,
                    evaluated_items=evaluated_items:
                    self._copy_artifact_load_all(
                        offset, dataset, evaluated_items
                    )
                )
            self.copy_load_all_buttons.append(cla_button)
            grid.addWidget(cla_button, row, 5)

            qa_button = QPushButton('Q/A')
            qa_button.setEnabled(False)
            qa_button.setToolTip('QA not yet available')
            qa_button.setAccessibleName(f'{request.label} QA')
            self.qa_buttons.append(qa_button)
            grid.addWidget(qa_button, row, 6)

        grid.setColumnStretch(2, 1)
        grid.setRowStretch(len(self.spec.outputs) + 2, 1)
        self._replace_scroll_content(content)
        self.l_page.setText(f'Focused: {subject}')
        self.b_prev.setEnabled(False)
        self.b_next.setEnabled(False)
        self._update_scan_status()
        if dataset is None:
            self.l_scan_status.setText(
                f'No {self.task} datasets are available for {subject}'
            )

    def refresh(self):
        self._update_filter_scan()
        if self.focused_subject is not None:
            self._refresh_focused_subject()
            return
        subjects = self._subjects()
        total_pages = self._total_pages()
        if total_pages == 0:
            self.page = 0
        else:
            self.page = min(self.page, total_pages - 1)
        start = self.page * self._page_size()
        page_subjects = subjects[start:start + self._page_size()]

        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setHorizontalSpacing(3)
        grid.setVerticalSpacing(2)
        grid.addWidget(QLabel('Derivative'), 0, 0, 2, 1)
        self.indicators = []
        self.subject_labels = []
        self.subject_buttons = []
        self.path_fields = []
        self.qa_buttons = []
        self.copy_path_buttons = []
        self.copy_load_buttons = []
        self.copy_load_all_buttons = []
        self._displayed_dataset_keys = set()
        columns = []
        column = 1
        for subject in page_subjects:
            datasets = self._datasets(subject)
            if not datasets:
                datasets = [None]
            subject_button = QPushButton(subject)
            subject_button.setToolTip(f'Show processing details for {subject}')
            subject_button.clicked.connect(
                lambda checked=False, subject=subject:
                self._toggle_subject_focus(subject)
            )
            self.subject_buttons.append(subject_button)
            grid.addWidget(subject_button, 0, column, 1, len(datasets))
            for dataset in datasets:
                run_label = QLabel(_dataset_run(dataset) if dataset is not None else '—')
                alignment = getattr(QtCore.Qt, 'AlignmentFlag', QtCore.Qt)
                run_label.setAlignment(alignment.AlignCenter)
                grid.addWidget(run_label, 1, column)
                columns.append((column, subject, dataset))
                if dataset is not None:
                    self._displayed_dataset_keys.add(
                        self._dataset_key(dataset)
                    )
                grid.setColumnStretch(column, 1)
                column += 1

        for row, request in enumerate(self.spec.outputs, start=2):
            name = QLabel(request.label)
            name.setToolTip(request.label)
            grid.addWidget(name, row, 0)

        for column, subject, dataset in columns:
            evaluated_items, error, pending, first_failure = (
                self._evaluation_display(subject, dataset)
            )
            for offset, request in enumerate(self.spec.outputs):
                evaluated = evaluated_items[offset] if offset < len(evaluated_items) else None
                indicator = self._make_indicator(
                    subject,
                    dataset,
                    request,
                    evaluated,
                    error,
                    pending,
                    first_failure,
                    offset,
                )
                self.indicators.append(indicator)
                grid.addWidget(indicator, offset + 2, column)

        grid.setColumnMinimumWidth(0, 185)
        grid.setRowStretch(len(self.spec.outputs) + 2, 1)
        self._replace_scroll_content(content)
        self.l_page.setText(f'{self.page + 1} / {total_pages}' if total_pages else '0 / 0')
        self.b_prev.setEnabled(self.page > 0)
        self.b_next.setEnabled(self.page + 1 < total_pages)
        self._prefetch_page_window(subjects)
        self._update_scan_status()


## Create subject tile
class Subject_Tile(QWidget):
    # SubjidButton -- MEG () MRI () FS ()
    def __init__(self,bids_info, task_filter='All', qa_file=None):
        super(Subject_Tile, self).__init__()
        
        self.bids_info = bids_info
        if qa_file != None:
            self.bids_info.qa_file = qa_file
        self.meg_count = self.bids_info.meg_count
        # self.meg_status = 'GOOD'
        self.mri_status = self.get_mri_status()
        self.fs_status = self.get_fs_status()
        self.evt_status = 'GOOD'
        self.qa_file = qa_file
        
        self.subj_button = QPushButton(self) 
        self.subj_button.setText(bids_info.subject) 
        self.subj_button.clicked.connect(self.clicked)
        
        layout = QHBoxLayout()
        layout.addWidget(self.subj_button)
        
        if task_filter != 'All':
            self.filtered_tasklist = [i for i in self.bids_info.meg_list if i.task==task_filter]
            self.meg_status = self.get_meg_status()
        else:
            self.filtered_tasklist = self.bids_info.meg_list
            self.meg_status = self.get_meg_status()
            
        
        for tag in ['Meg', 'Mri','FS','EVT']:
            color = self.color(tag)
            if tag=='Meg':
                tag+= f' {str(len(self.filtered_tasklist))}'
                    
            tmp = QLabel(tag)
            layout.addWidget(tmp)
            if color == 'red':
                status_txt = '  /  '
            else:
                status_txt = '     '
            tmp = QLabel(status_txt)
            tmp.setAutoFillBackground(True)
            tmp.setStyleSheet(f"background-color: {color}")
            layout.addWidget(tmp)
        self.setLayout(layout)

    @property
    def mri(self):
        """Return the current QA-selected MRI for this subject."""

        return self.bids_info.mri
    
    def clicked(self):
        '''This will eventually open the subject QA'''
        self.subj_button.setText('X_'+self.bids_info.subject+'_X')
        self.subj_button.adjustSize()
        self.w = Subject_GUI(bids_info = self.bids_info, qa_file=self.qa_file)
        self.w.show()
    
    def get_meg_status(self):
        if len(self.filtered_tasklist) == 0:
            return 'BAD'
        else:
            return 'GOOD'
    
    def get_fs_status(self):
        if self.bids_info.fs_recon['fs_success']:
            return 'GOOD'
        else:
            return 'BAD'
    
    def get_mri_status(self):
        if self.bids_info.mri=='Multiple':
            return 'BAD'
        elif self.bids_info.mri==None:
            return 'BAD'
        
        if self.bids_info.mri_json_qa == 'GOOD':
            return 'GOOD'
        else:
            return 'BAD'
    
    def color(self, tag=None):
        if getattr(self, tag.lower()+'_status') == 'GOOD':
            return 'green'
        else:
            return 'red'
        
       
class Subject_GUI(QWidget):        
    '''All the subject level QA at a finer detail'''
    def __init__(self, bids_info, qa_file=None):
        super(Subject_GUI, self).__init__()
        self.bids_info = bids_info
        if qa_file !=None:
            self.qa_file=qa_file
        
        ## Save button
        main_layout = QVBoxLayout()
        top_button_layout = QHBoxLayout()
        self.b_save = QPushButton('Save')
        self.b_save.clicked.connect(self.save)
        top_button_layout.addWidget(self.b_save)
        self.b_launch_datproc = QPushButton('Run Datproc')
        self.b_launch_datproc.clicked.connect(self.open_datproc_dialog)
        top_button_layout.addWidget(self.b_launch_datproc)
        
        if self.bids_info.mri == 'Multiple':
            mri_picker_layout = QHBoxLayout()
            self.b_mri_override_selection = QComboBox()
            self.b_mri_override_selection.addItems(self.get_mri_choices())
            mri_picker_layout.addWidget(self.b_mri_override_selection)
            self.b_mri_override_activate = QPushButton('Set MRI')
            self.b_mri_override_activate.clicked.connect(self.override_mri)
            mri_picker_layout.addWidget(self.b_mri_override_activate)
            top_button_layout.addLayout(mri_picker_layout)
        #Set an else statement to force an override
        
        # <<<<<<<<_-- Finish BIDSapp section
        # self.b_launch_bids_app = QPushButton('Run BIDSapp')
        # self.b_launch_bids_app.clicked.connect(self.open_bids_app_dialog)
        # top_button_layout.addWidget(self.b_launch_bids_app)
        
        main_layout.addLayout(top_button_layout)
        # main_layout.addWidget(self.b_save)
        main_layout.addWidget(QLabel(bids_info.__repr__()))
        
        ## Plotting
        plot_widget_layout = QHBoxLayout()
        self.b_plot_fids = QPushButton('Plot FIDS')
        self.b_plot_fids.clicked.connect(self.plot_fids)
        plot_widget_layout.addWidget(self.b_plot_fids)
                
        self.b_plot_3Dcoreg = QPushButton('Plot 3D Coreg')
        self.b_plot_3Dcoreg.clicked.connect(self.plot_3d_coreg)
        plot_widget_layout.addWidget(self.b_plot_3Dcoreg)
                
        self.b_plot_meg = QPushButton('Plot MEG Data')
        self.b_plot_meg.clicked.connect(self.plot_meg)
        plot_widget_layout.addWidget(self.b_plot_meg)
        main_layout.addLayout(plot_widget_layout)
        
        # MEG chooser and filter parameters
        meg_display_layout = QHBoxLayout()
        self.b_chooser_meg = QComboBox()
        self.b_chooser_meg.addItems(self.get_meg_choices())
        meg_display_layout.addWidget(self.b_chooser_meg)
        meg_display_layout.addWidget(QLabel('fmin'))
        self.b_fmin = QLineEdit()
        meg_display_layout.addWidget(self.b_fmin)
        meg_display_layout.addWidget(QLabel('fmax'))
        self.b_fmax = QLineEdit()
        meg_display_layout.addWidget(self.b_fmax)
        meg_display_layout.addWidget(QLabel('notch'))
        self.b_f_mains = QCheckBox()
        self.b_f_mains.setCheckState(QtCore.Qt.CheckState.Checked)
        meg_display_layout.addWidget(self.b_f_mains)
        self.b_plot_montage = QComboBox()
        self.b_plot_montage.addItems(montages.keys())
        meg_display_layout.addWidget(self.b_plot_montage)
        self.b_write_bads = QPushButton('WriteBads')
        self.b_write_bads.setEnabled(False)
        self.b_write_bads.clicked.connect(self.msg_confirm_write_bads)
        meg_display_layout.addWidget(self.b_write_bads)
        main_layout.addLayout(meg_display_layout)

        # Add an events display -- SEt this to update after selection
        self.b_meg_events = QLabel(self.get_meg_events())
        self.b_chooser_meg.currentIndexChanged.connect(self.update_chooser_meg_idx)
        main_layout.addWidget(self.b_meg_events)
        
        self.setLayout(main_layout)
        
    def update_chooser_meg_idx(self):
        self.b_meg_events.setText(self.get_meg_events())
        
    def get_meg_events(self):
        megidx_ = self.b_chooser_meg.currentIndex()
        megtmp_ = self.bids_info.meg_list[megidx_]
        if hasattr(self, 'qa_file'):
            megtmp_.load()
            qa_dict = read_yml(self.qa_file)
            qa_dframe = qa_dataset(megtmp_.raw, task_type=megtmp_.task, qa_dict=qa_dict)
            return qa_dframe
        else:
            try:
                return megtmp_.event_counts.__repr__().replace('description\n','').replace('Name: count, dtype: int64','')
            except:
                return 'No Events to list'
        
    def get_meg_choices(self):
        return [f'{i}: {j.fname}' for i,j in enumerate(self.bids_info.meg_list)]

    def get_current_meg_dataset(self):
        return self.bids_info.meg_list[self.b_chooser_meg.currentIndex()]

    def get_current_task(self):
        return self.get_current_meg_dataset().task
    
    def get_mri_choices(self):
        return [f'{i}: {op.basename(j)}' for i,j in enumerate(self.bids_info.all_mris)]
        
    def plot_meg(self):
        idx = self.b_chooser_meg.currentIndex()
        fmin = self.b_fmin.text().strip()
        fmax = self.b_fmax.text().strip()
        tmp_idx = self.b_plot_montage.currentIndex()
        tmp_choice = list(montages.keys())[tmp_idx]
        montage_choice = montages[tmp_choice]
        print(montage_choice)
        if (fmin == '') or (fmin.lower() == 'none'):
            fmin = None
        else:
            fmin = float(fmin)
        if (fmax == '') or (fmax.lower() == 'none'):
            fmax = None
        else:
            fmax = float(fmax)
        
        if self.b_f_mains.isChecked() == True:
            _f_mains = 60.0
        else:
            _f_mains = False
        try:
            self.meg_browser = self.bids_info.plot_meg(
                idx=idx,
                hp=fmin,
                lp=fmax,
                montage=montage_choice,
                f_mains=_f_mains,
                browser_backend='qt',
                block=False,
            )
            dataset = self.bids_info.meg_list[idx]
            self._plotted_meg = (dataset.rel_path, self.bids_info.current_meg_dset,
                                 dataset.raw)
            self.b_write_bads.setEnabled(True)
        except Exception as error:
            QMessageBox.critical(
                self,
                'MEG Plot Failed',
                str(error),
            )
        # i=0   #try to get the 
        # while not tmp._closed:
        #     print(i)
        #     QTimer.singleShot(2000)

        
    def msg_confirm_write_bads(self):
        rel_path, raw, source_raw = self._plotted_meg
        # MNE copies the browser's bad-channel list back to Raw on close.
        browser_state = getattr(self.meg_browser, 'mne', None)
        info = browser_state.info if browser_state is not None else raw.info
        bad_channels = list(info['bads'])
        bads = self.bids_info.collect_meg_bads(raw, bad_channels, source_raw)

        msg = QMessageBox(self)
        msg.setWindowTitle('WriteBads')
        msg.setText(f'Save bad channels and segments for {op.basename(rel_path)} '
                    'to the subject’s megQA YAML?')
        channels = ', '.join(bads['channels']) or 'None'
        msg.setInformativeText(f'Bad channels\n{channels}\n\n'
                               f'Bad segments (epochs)\n{len(bads["segments"])}')
        msg.setDetailedText(f'{rel_path}\n{self.bids_info.qa_default_fname}')
        msg.setStandardButtons(QMessageBox.StandardButton.No | QMessageBox.StandardButton.Save)
        msg.setDefaultButton(QMessageBox.StandardButton.No)
        if msg.exec() == QMessageBox.StandardButton.Save:
            try:
                self.bids_info.save_meg_bads(rel_path, raw, bad_channels, source_raw)
            except Exception as error:
                QMessageBox.critical(self, 'WriteBads Failed', str(error))

    def plot_fids(self):
        try:
            self.fids_figure = self.bids_info.plot_mri_fids()
        except Exception as error:
            QMessageBox.critical(
                self,
                'FIDS Plot Failed',
                str(error),
            )
    
    def plot_3d_coreg(self):
        idx = self.b_chooser_meg.currentIndex()
        head_surface = find_head_surface(
            self.bids_info.subject,
            self.bids_info.subjects_dir,
        )
        if head_surface is None:
            status = QMessageBox(self)
            status.setWindowTitle('Generating Head Surface')
            status.setText('Generating head surface, may take a minute.')
            status.setStandardButtons(QMessageBox.StandardButton.NoButton)
            status.setModal(False)
            status.show()
            QApplication.processEvents()
            self.b_plot_3Dcoreg.setEnabled(False)

            generation_error = None
            try:
                make_fast_head_surface(
                    self.bids_info.subject,
                    self.bids_info.subjects_dir,
                )
            except Exception as error:
                generation_error = error
            finally:
                # A buttonless QMessageBox can ignore close(). Accept it as a
                # dialog, then process the hide/delete events before opening
                # the 3D renderer.
                status.accept()
                status.deleteLater()
                self.b_plot_3Dcoreg.setEnabled(True)
                QApplication.processEvents()

            if generation_error is not None:
                QMessageBox.critical(
                    self,
                    'Head Surface Generation Failed',
                    str(generation_error),
                )
                return
        try:
            self.bids_info.plot_3D_coreg(idx=idx)
        except Exception as error:
            QMessageBox.critical(
                self,
                '3D Coregistration Failed',
                str(error),
            )
        
    def save(self):
        self.bids_info.save(overwrite=True, preserve_meg_bads=True)
    
    def override_mri(self):
        idx = self.b_mri_override_selection.currentIndex()
        mri_to_set = self.bids_info.all_mris[idx]
        self.bids_info.mri_selection_override(override_mri=mri_to_set)

    def open_datproc_dialog(self):
        self.datproc_dialog = DatprocSubmissionDialog(self)
        self.datproc_dialog.exec()
        
        
                              
        




## create the window 

class BIDS_Project_Window(QMainWindow):
    def __init__(self, bids_root=os.getcwd(), gridsize_row=8, gridsize_col=5, 
                 bids_project=None):
        super(BIDS_Project_Window, self).__init__()
        self.bids_root = bids_project.bids_root
        self.setGeometry(100,100, 250*gridsize_col, 100*gridsize_row)
        self.setWindowTitle(f'BIDS Folder: {self.bids_root}')
        self.gridsize_row = gridsize_row
        self.gridsize_col = gridsize_col
        self.bids_project = bids_project
        self.page_idx = 0
        self.subject_start_idx = 0
        self.last_page_idx = self._last_page_for_project()
        self.make_task_set()
        self.selected_task = 'All'
        self.qa_file=None
        
        # Finalize Widget and dispaly
        # main_layout = self.setup_full_layout()
        widget = QWidget()
        widget.setLayout(self.setup_full_layout())
        self.setCentralWidget(widget)
    
    def setup_full_layout(self):
        main_layout = QVBoxLayout()

        # Setup up Top Button Row
        top_buttons_layout = QHBoxLayout()
        self.b_choose_bids_root = QPushButton('BIDS Directory')
        self.b_choose_bids_root.clicked.connect(self.select_bids_root)
        self.b_add_dataset = QPushButton('Add Dataset')
        self.b_add_dataset.clicked.connect(self.open_dataset_gui)
        self.b_choose_qa_file = QPushButton('QA file')
        self.b_choose_qa_file.clicked.connect(self.select_qa_file)
        self.b_subject_number = QLabel(f'Subject Totals: #{len(self.bids_project.subjects)}')
        top_buttons_layout.addWidget(self.b_choose_bids_root)
        top_buttons_layout.addWidget(self.b_add_dataset)
        top_buttons_layout.addWidget(self.b_choose_qa_file)
        top_buttons_layout.addWidget(self.b_subject_number)
        self.b_task_chooser = QComboBox()
        self.b_task_chooser.addItems(self.task_set)
        self.b_task_chooser.currentIndexChanged.connect(self.filter_task_qa_vis)
        top_buttons_layout.addWidget(self.b_task_chooser)
        self.b_project_datproc = QPushButton('Batch Datproc')
        self.b_project_datproc.clicked.connect(self.open_project_datproc_dialog)
        top_buttons_layout.addWidget(self.b_project_datproc)
        self.b_gen_qa_imgs = QPushButton('Gen QA Imgs')
        self.b_gen_qa_imgs.clicked.connect(self.open_analysis_qa_dialog)
        top_buttons_layout.addWidget(self.b_gen_qa_imgs)
        self.b_review_qa_imgs = QPushButton('Review QA Imgs')
        self.b_review_qa_imgs.clicked.connect(self.open_qa_image_viewer)
        top_buttons_layout.addWidget(self.b_review_qa_imgs)
        self.b_proc_review = QPushButton('ProcReview')
        self.b_proc_review.clicked.connect(self.open_proc_review_dialog)
        top_buttons_layout.addWidget(self.b_proc_review)
        self.b_out_project_chooser = QComboBox()
        #Add Project output directory
        # tmp_ = glob.glob('*', root_dir=op.join(self.bids_project.bids_root, 'derivatives'))
        # derivatives_dirs = [i for i in tmp_ if op.isdir(op.join(self.bids_project.bids_root, 'derivatives', i))]
        # for i in ['freesurfer', 'megQA']: 
        #     if i in derivatives_dirs: derivatives_dirs.remove(i)
        # self.b_out_project_chooser.addItems(derivatives_dirs)
        # top_buttons_layout.addWidget(self.b_out_project_chooser)
        
        
        
        main_layout.addLayout(top_buttons_layout)
        
        # Add Subject Chooser Grid Layer
        subjs_layout = self.init_subjects_layout()
        main_layout.addLayout(subjs_layout)
        
        # Add Bottom Row Buttons
        #-Freesurfer-
        bottom_buttons_layout = QHBoxLayout()
        _needs_fs = len(self.bids_project.issues['Freesurfer_notStarted'])
        self.b_run_freesurfer = QPushButton(f'Run Freesurfer (N={_needs_fs})')
        self.b_run_freesurfer.clicked.connect(self.proc_freesurfer)
        bottom_buttons_layout.addWidget(self.b_run_freesurfer)
        #-MRI Prep-
        self.b_run_mriprep = QPushButton('Run MRIPrep')
        self.b_run_mriprep.clicked.connect(self.proc_mriprep)
        bottom_buttons_layout.addWidget(self.b_run_mriprep)
        #-MRI Prep Vol/Surf selection
        self.b_mri_volSurf_selection = QComboBox()
        self.b_mri_volSurf_selection.addItems(['Surf','Vol'])
        bottom_buttons_layout.addWidget(self.b_mri_volSurf_selection)
        #-Next / Prev Page buttons
        self.b_next_page = QPushButton('Next')
        self.b_next_page.clicked.connect(self.increment_page_idx)
        self.b_prev_page = QPushButton('Prev')
        self.b_prev_page.clicked.connect(self.decrement_page_idx)
        bottom_buttons_layout.addWidget(self.b_prev_page)
        bottom_buttons_layout.addWidget(self.b_next_page)
        #-Page Counter-
        self.b_current_page_idx = QLabel(f'Page: {self.page_idx} / {self.last_page_idx}')
        bottom_buttons_layout.addWidget(self.b_current_page_idx)
        
        #Finalize
        main_layout.addLayout(bottom_buttons_layout)
        return main_layout
    
    def make_task_set(self):
        self.task_set = {'All':''}
        for bids_key in self.bids_project.subjects.keys():
            bids_info = self.bids_project.subjects[bids_key]
            for dset in bids_info.meg_list:
                if dset.task not in self.task_set.keys():
                    self.task_set[dset.task] = 1
                else:
                    self.task_set[dset.task] += 1
        _keysort = sorted(list(self.task_set.keys()))
        _tmp = [f'{i} : {self.task_set[i]}' for i in _keysort]
        self.task_set = _tmp

    def get_available_task_names(self):
        return [i.split(':')[0].strip() for i in self.task_set if i.split(':')[0].strip() != 'All']
        
    def filter_task_qa_vis(self):
        'Get the task from the chosen task set'
        idx = self.b_task_chooser.currentIndex()
        self.selected_task = self.task_set[idx].split(':')[0].strip()
        self.update_subjects_layout()
        
    
            
    
    def update_page_idx_display(self):
        self.b_current_page_idx.setText(f'Page: {self.page_idx} / {self.last_page_idx}')
    
    def increment_page_idx(self):
        if self.page_idx<self.last_page_idx:
            self.page_idx+=1
            self.update_page_idx_display()
            self.subject_start_idx += (self.gridsize_col * self.gridsize_row)
            self.update_subjects_layout()
        else:
            pass
    
    def decrement_page_idx(self):
        if self.page_idx==0:
            pass
        else:
            self.page_idx-=1
            self.update_page_idx_display()
            self.subject_start_idx -= (self.gridsize_col * self.gridsize_row)
            self.update_subjects_layout()
            
        
    
    def select_qa_file(self):
        qa_file, filter = QtWidgets.QFileDialog.getOpenFileName(self, 'Select QA file',
                                                             filter='*.yml')
        self.qa_file = qa_file
        self.update_subjects_layout()
        
    
    def proc_freesurfer(self):
        'Loop over subjects that do not have a fs dir and run fs'
        issues = self.bids_project.issues
        freesurfer_proclist=[] 
        for subject, bids_info in self.bids_project.subjects.items():
            if subject in issues['Freesurfer_notStarted']:
                print(f'Submitting sbatch job for {subject}')
                bids_info.proc_freesurfer()
    
    
    def proc_mriprep(self):
        'Run bem/src/fwd/trans for the datasets'
        'Pre-req checks - Freesurfer and fids'
        issues = self.bids_project.issues
        mriprep_proclist=[]
        if self.b_mri_volSurf_selection.currentText().lower() == 'surf':
            surf = True
        elif self.b_mri_volSurf_selection.currentText().lower() == 'vol':
            surf = False
        for subject, bids_info in self.bids_project.subjects.items():
            if (subject in issues['Freesurfer_failed']) or (subject in issues['Freesurfer_notStarted']):
                continue
            else:
                mriprep_proclist.append(subject)
        task = self.selected_task.split(':')[0].strip()
        for subject in mriprep_proclist:
            self.bids_project.subjects[subject].mri_preproc(surf=surf, fname='all')
    
    def open_project_datproc_dialog(self):
        self.project_datproc_dialog = ProjectDatprocSubmissionDialog(self)
        self.project_datproc_dialog.exec()

    def open_analysis_qa_dialog(self):
        """Choose a processing script for subject-analysis QA."""
        active = getattr(self, 'analysis_qa_dialog', None)
        if active is not None and active.isVisible():
            active.raise_()
            active.activateWindow()
            return
        script, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Select processing script for QA images', DATPROC_DIR, 'Python scripts (*.py)',
        )
        if not script:
            return
        try:
            dialog = AnalysisQADialog(self, script)
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, 'Cannot Generate QA Images', str(error))
            return
        if active is not None:
            active.deleteLater()
        self.analysis_qa_dialog = dialog
        dialog.show()

    def open_qa_image_viewer(self):
        """Choose and open generated QA images for the current BIDS dataset."""
        root = self.bids_project.bids_root
        active = getattr(self, 'qa_image_viewer', None)
        if active is not None and active.isVisible() and self._qa_viewer_root == root:
            active.raise_()
            active.activateWindow()
            return
        selector = QAImageSelectionDialog(root, DATPROC_DIR, self)
        try:
            if selector.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                return
            if not hasattr(self, '_qa_status_writer'):
                self._qa_status_writer = QAStatusWriter.for_application()
                self._qa_status_writer.finished.connect(self._report_qa_save)
            viewer = QAImageViewer(selector.qa_root, selector.qa_name, selector.images,
                                   self._qa_status_writer, self)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, 'Cannot Open QA Images', str(error))
            return
        finally:
            selector.deleteLater()
        if active is not None:
            active.close()
            active.deleteLater()
        self.qa_image_viewer = viewer
        self._qa_viewer_root = root
        viewer.show()

    def _report_qa_save(self, path, key, _status, error):
        if error is not None:
            self.statusBar().showMessage(f"Could not save {' / '.join(key)} to {path} — {error}",
                                         15000)

    def open_proc_review_dialog(self):
        """Choose a template processing script and open its derivative review."""
        processing_file, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            'Select processing script to review',
            DATPROC_DIR,
            'Python scripts (*.py)',
        )
        if not processing_file:
            return
        try:
            self.proc_review_dialog = ProcReviewDialog(
                self,
                processing_file,
                parent=self,
            )
        except ProcessingScriptError as exc:
            QMessageBox.warning(
                self,
                'Cannot Review Processing Script',
                str(exc),
            )
            return
        self.proc_review_dialog.exec()

    def open_dataset_gui(self):
        """Open the dataset staging workflow for the current BIDS root."""
        current_window = getattr(self, 'dataset_gui', None)
        if current_window is not None and current_window.isVisible():
            current_window.showNormal()
            current_window.raise_()
            current_window.activateWindow()
            return

        from nih2mne.GUI.dataset_gui import GUI_MainWindow

        self.dataset_gui = GUI_MainWindow(
            bids_root=self.bids_project.bids_root,
        )
        self.dataset_gui.bids_import_finished.connect(
            self.reload_bids_project
        )
        self.dataset_gui.show()

    def _last_page_for_project(self):
        """Return the zero-based final page for the current project."""
        page_size = self.gridsize_row * self.gridsize_col
        subject_count = len(self.bids_project.subjects)
        return max(0, (subject_count - 1) // page_size)

    def reload_bids_project(self, bids_root=None, force_update=True):
        """Reload project data from disk and refresh all project controls."""
        root = bids_root or self.bids_project.bids_root
        try:
            refreshed_project = bids_project(
                bids_root=root,
                force_update=force_update,
            )
        except Exception as error:
            QMessageBox.critical(
                self,
                'BIDS Project Reload Failed',
                str(error),
            )
            return False

        previous_task = self.selected_task
        self.bids_project = refreshed_project
        self.bids_root = refreshed_project.bids_root
        self.setWindowTitle(f'BIDS Folder: {self.bids_root}')

        self.make_task_set()
        available_tasks = {
            entry.split(':')[0].strip() for entry in self.task_set
        }
        self.selected_task = (
            previous_task if previous_task in available_tasks else 'All'
        )
        self.b_task_chooser.blockSignals(True)
        self.b_task_chooser.clear()
        self.b_task_chooser.addItems(self.task_set)
        selected_index = next(
            (
                index for index, entry in enumerate(self.task_set)
                if entry.split(':')[0].strip() == self.selected_task
            ),
            0,
        )
        self.b_task_chooser.setCurrentIndex(selected_index)
        self.b_task_chooser.blockSignals(False)

        self.subject_keys = sorted(self.bids_project.subjects)
        self.page_idx = 0
        self.subject_start_idx = 0
        self.last_page_idx = self._last_page_for_project()
        self.b_subject_number.setText(
            f'Subject Totals: #{len(self.bids_project.subjects)}'
        )
        self.b_current_page_idx.setText(
            f'Page: {self.page_idx} / {self.last_page_idx}'
        )
        needs_fs = len(self.bids_project.issues['Freesurfer_notStarted'])
        self.b_run_freesurfer.setText(f'Run Freesurfer (N={needs_fs})')
        self.update_subjects_layout()
        return True

    def select_bids_root(self):
        selected_root = QtWidgets.QFileDialog.getExistingDirectory(
            self, 'Select Folder'
        )
        if selected_root:
            self.reload_bids_project(
                bids_root=selected_root,
                force_update=False,
            )
        
    def update_subjects_layout(self):
        tile_idxs = np.arange(self.gridsize_row * self.gridsize_col)
        tile_idxs_grid = tile_idxs.reshape(self.gridsize_row, self.gridsize_col)
        row_idxs, col_idxs = np.unravel_index(tile_idxs, [self.gridsize_row, self.gridsize_col])
        i=self.subject_start_idx
        for row_idx, col_idx in zip(row_idxs, col_idxs):
            _for_replace = self.subjs_layout.itemAtPosition(row_idx, col_idx)
            widget = _for_replace.widget()
            widget.deleteLater()
            if i+1 > len(self.bids_project.subjects):
                self.subjs_layout.addWidget(QLabel(''), row_idx, col_idx)
            else:
                bids_info = self.bids_project.subjects[self.subject_keys[i]]
                self.subjs_layout.addWidget(Subject_Tile(bids_info, task_filter=self.selected_task, qa_file=self.qa_file), row_idx, col_idx)
            i+=1
        
        
    def init_subjects_layout(self):
        self.subjs_layout = QGridLayout()
        self.subject_keys = sorted(list(self.bids_project.subjects.keys()))
        
        tile_idxs = np.arange(self.gridsize_row * self.gridsize_col)
        tile_idxs_grid = tile_idxs.reshape(self.gridsize_row, self.gridsize_col)
        row_idxs, col_idxs = np.unravel_index(tile_idxs, [self.gridsize_row, self.gridsize_col])
        i=0
        for row_idx, col_idx in zip(row_idxs, col_idxs):
            if i+1 > len(self.bids_project.subjects):
                self.subjs_layout.addWidget(QLabel(''), row_idx, col_idx)
            else:
                bids_info = self.bids_project.subjects[self.subject_keys[i]]
                self.subjs_layout.addWidget(Subject_Tile(bids_info), row_idx, col_idx)
            i+=1
        return self.subjs_layout
            
#%%

#bids_pro = bids_project(bids_root='/fast2/BIDS')
#app = QApplication(sys.argv)
#win = BIDS_Project_Window(bids_project = bids_pro) 
#win.show()
#sys.exit(app.exec())

#%%

def window(bids_project=None, num_rows=6, num_cols=4):
    os.chdir(bids_project.bids_root)
    app = QApplication.instance()
    owns_event_loop = app is None
    if owns_event_loop:
        app = QApplication(sys.argv)
    win = BIDS_Project_Window(bids_project = bids_project, 
                              gridsize_row=num_rows, gridsize_col=num_cols)
    win.show()
    if owns_event_loop:
        sys.exit(app.exec())
    return win
    
def cmdline_main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-bids_root', help='Path to your BIDS folder', 
                        default=os.getcwd())
    parser.add_argument('-num_rows', help='Number of subject rows',
                        default=6, type=int)
    parser.add_argument('-num_cols', help='Number of subject columns',
                        default=4, type=int)
    args = parser.parse_args()
    bids_root = args.bids_root
    
    bids_pro = bids_project(bids_root=bids_root)
    window(bids_project=bids_pro, num_rows=args.num_rows, num_cols=args.num_cols)

if __name__ == '__main__':
    cmdline_main()


    
