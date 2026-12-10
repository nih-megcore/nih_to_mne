#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os.path as op
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import dill
import mne
import numpy as np
import pytest
import yaml

import nih2mne.dataQA.bids_project_interface as bids_interface
from nih2mne.dataQA.bids_project_interface import (
    _subject_bids_info,
    load_megqa_file,
    reinitialize_megqa_files,
    reinitialize_megqa_pickles,
    subject_bids_info,
)


def test_plot_3d_coreg_resolves_linked_bids_paths(tmp_path, monkeypatch):
    source_root = tmp_path / 'source'
    source_subject = source_root / 'sub-01'
    source_mri = source_subject / 'anat' / 'sub-01_T1w.nii.gz'
    source_meg = source_subject / 'meg' / 'sub-01_task-rest_meg.ds'
    source_mri.parent.mkdir(parents=True)
    source_meg.mkdir(parents=True)
    annex_key = (
        'SHA256E-s6458244--'
        '76dae4b73d485fc57f1a1ae55eaf3d28a9614d45183403f8076960d88076a097'
        '.nii.gz'
    )
    annex_object = (
        source_root / '.git' / 'annex' / 'objects' / 'ab' / 'cd' /
        annex_key / annex_key
    )
    annex_object.parent.mkdir(parents=True)
    annex_object.touch()
    source_mri.symlink_to(op.relpath(annex_object, source_mri.parent))
    source_mri.with_suffix('').with_suffix('.json').write_text('{}')

    linked_root = tmp_path / 'linked'
    linked_root.mkdir()
    (linked_root / 'sub-01').symlink_to(source_subject, target_is_directory=True)
    linked_mri = linked_root / 'sub-01' / 'anat' / source_mri.name
    linked_meg = linked_root / 'sub-01' / 'meg' / source_meg.name

    class FakeDataset:
        fname = source_meg.name
        rel_path = str(linked_meg)
        raw = SimpleNamespace(info={'test': 'info'})

        def load(self):
            return None

    bids_info = _subject_bids_info.__new__(_subject_bids_info)
    bids_info.subject = 'sub-01'
    bids_info.subjects_dir = str(tmp_path / 'subjects')
    bids_info.mri = str(linked_mri)
    bids_info.meg_list = [FakeDataset()]

    parsed_paths = []
    get_trans_calls = []
    plot_calls = []

    def fake_get_bids_path(path, check=False):
        parsed_paths.append((path, check))
        return path

    def fake_get_trans(bids_path, **kwargs):
        get_trans_calls.append((bids_path, kwargs))
        return 'head-mri-trans'

    monkeypatch.setattr(
        bids_interface.mne_bids, 'get_bids_path_from_fname', fake_get_bids_path)
    monkeypatch.setattr(
        bids_interface.mne_bids, 'get_head_mri_trans', fake_get_trans)
    monkeypatch.setattr(
        bids_interface.mne.viz,
        'plot_alignment',
        lambda *args, **kwargs: plot_calls.append((args, kwargs)),
    )

    bids_info.plot_3D_coreg(idx=0)

    assert source_mri.resolve() == annex_object
    assert parsed_paths == [
        (str(source_meg.resolve()), False),
        (str(source_mri), False),
    ]
    assert get_trans_calls[0][0] == str(source_meg.resolve())
    assert get_trans_calls[0][1]['t1_bids_path'] == str(source_mri)
    assert plot_calls[0][1]['trans'] == 'head-mri-trans'


def test_plot_meg_uses_requested_nonblocking_browser(monkeypatch):
    plot_calls = []
    backend_calls = []

    class FakeRaw:
        def copy(self):
            return self

        def load_data(self):
            return self

        def plot(self, **kwargs):
            plot_calls.append(kwargs)
            return 'browser'

    class FakeDataset:
        raw = FakeRaw()

        def load(self):
            return None

    meg_list = bids_interface.meglist_class.__new__(
        bids_interface.meglist_class
    )
    meg_list.meg_list = [FakeDataset()]
    monkeypatch.setattr(
        bids_interface.mne.viz,
        'set_browser_backend',
        lambda backend: backend_calls.append(backend),
    )

    browser = meg_list.plot_meg(
        idx=0,
        browser_backend='qt',
        block=False,
    )

    assert browser == 'browser'
    assert backend_calls == ['qt']
    assert plot_calls == [{
        'highpass': None,
        'lowpass': None,
        'block': False,
    }]


def test_plot_mri_fids_is_nonblocking_and_interactive(monkeypatch):
    plot_calls = []
    monkeypatch.setattr(
        'nih2mne.utilities.qa_fids.plot_fids_qa',
        lambda **kwargs: plot_calls.append(kwargs) or 'figure',
    )
    bids_info = bids_interface._subject_bids_info.__new__(
        bids_interface._subject_bids_info
    )
    bids_info.subject = 'sub-01'
    bids_info.bids_root = '/bids'
    bids_info.mri = '/bids/sub-01/anat/sub-01_T1w.nii.gz'

    figure = bids_info.plot_mri_fids()

    assert figure == 'figure'
    assert plot_calls == [{
        'subjid': 'sub-01',
        'bids_root': '/bids',
        'outfile': False,
        'block': False,
        'mri_override': ['/bids/sub-01/anat/sub-01_T1w.nii.gz'],
    }]


def test_update_bids_root_after_project_move(tmp_path):
    old_root = tmp_path / 'old_project'
    new_root = tmp_path / 'new_project'
    anat_dir = old_root / 'sub-01' / 'anat'
    meg_dir = old_root / 'sub-01' / 'meg'
    anat_dir.mkdir(parents=True)
    meg_dir.mkdir(parents=True)

    mri = anat_dir / 'sub-01_T1w.nii'
    mri.touch()
    mri.with_suffix('.json').write_text(json.dumps({
        'AnatomicalLandmarkCoordinates': {
            'LPA': [0, 0, 0],
            'NAS': [0, 0, 0],
            'RPA': [0, 0, 0],
        },
    }))
    (meg_dir / 'sub-01_task-rest_meg.ds').mkdir()

    bids_info = _subject_bids_info('01', bids_root=old_root)
    bids_info.current_meg_dset = object()
    bids_info.save(overwrite=True)
    old_root.rename(new_root)

    bids_info = subject_bids_info('01', bids_root=new_root)

    assert bids_info.bids_root == str(new_root)
    assert bids_info.deriv_root == op.join(
        new_root, 'derivatives', bids_info.deriv_project)
    assert bids_info.qa_default_fname == op.join(
        new_root, 'derivatives', 'megQA', 'sub-01.yml')
    assert bids_info.subjects_dir == op.join(
        new_root, 'derivatives', 'freesurfer', 'subjects')
    assert bids_info.mri == op.join(
        new_root, 'sub-01', 'anat', 'sub-01_T1w.nii')
    assert bids_info.mri_json == op.join(
        new_root, 'sub-01', 'anat', 'sub-01_T1w.json')
    assert bids_info.mri_json_qa == 'GOOD'
    assert bids_info.meg_list[0].rel_path == op.join(
        new_root, 'sub-01', 'meg', 'sub-01_task-rest_meg.ds')
    assert not hasattr(bids_info, 'current_meg_dset')


def test_reinitialize_megqa_files_rescans_bids_tree(tmp_path):
    bids_root = tmp_path / 'bids'
    anat_dir = bids_root / 'sub-01' / 'anat'
    meg_dir = bids_root / 'sub-01' / 'meg'
    anat_dir.mkdir(parents=True)
    meg_dir.mkdir(parents=True)

    mri = anat_dir / 'sub-01_T1w.nii'
    mri.touch()
    mri.with_suffix('.json').write_text(json.dumps({
        'AnatomicalLandmarkCoordinates': {
            'LPA': [0, 0, 0],
            'NAS': [0, 0, 0],
            'RPA': [0, 0, 0],
        },
    }))
    (meg_dir / 'sub-01_task-rest_meg.ds').mkdir()

    stale_info = _subject_bids_info('01', bids_root=bids_root)
    stale_info.save(overwrite=True)
    (meg_dir / 'sub-01_task-noise_meg.ds').mkdir()

    rebuilt = reinitialize_megqa_files(bids_root)

    yaml_path = bids_root / 'derivatives' / 'megQA' / 'sub-01.yml'
    saved_info = load_megqa_file('sub-01', bids_root)

    assert list(rebuilt) == ['sub-01']
    assert saved_info.bids_root == str(bids_root)
    assert saved_info.qa_default_fname == str(yaml_path)
    assert sorted(dset.fname for dset in saved_info.meg_list) == [
        'sub-01_task-noise_meg.ds',
        'sub-01_task-rest_meg.ds',
    ]


@pytest.mark.parametrize('extension', ['.ds', '.fif'])
def test_megqa_bads_round_trip_and_clear(tmp_path, monkeypatch, extension):
    meg_dir = tmp_path / 'sub-01' / 'meg'
    meg_dir.mkdir(parents=True)
    first = meg_dir / f'sub-01_task-rest_run-01_meg{extension}'
    second = meg_dir / 'sub-01_task-rest_run-02_meg.ds'
    second.mkdir()
    raw = mne.io.RawArray(np.zeros((3, 500)),
                          mne.create_info(['MZC01', 'MZC02', 'MZC03'], 100, 'mag'),
                          first_samp=1000, verbose=False)
    raw.info['bads'] = ['MZC01', 'MZC03']
    raw.set_annotations(mne.Annotations(
        [0.5, 1.0, 4.0], [0.1, 0.2, 0], ['stim', 'bad_legacy', 'BAD boundary']))
    if extension == '.fif':
        raw.save(first, verbose=False)
    else:
        first.mkdir()
        (first / 'BadChannels').write_text('MZC01\nMZC03\n')
        (first / 'bad.segments').write_text('0\t1.0\t1.2\n')
        monkeypatch.setattr(mne.io, 'read_raw_ctf', lambda *args, **kwargs: raw.copy())
        monkeypatch.setattr(type(raw), 'compensation_grade', property(lambda self: 3))

    subject = subject_bids_info('01', bids_root=tmp_path)
    dataset = next(item for item in subject.meg_list if item.rel_path == str(first))
    yaml_path = tmp_path / 'derivatives' / 'megQA' / 'sub-01.yml'
    data = yaml.safe_load(yaml_path.read_text())
    entries = {entry['rel_path']: entry for entry in data['meg_list']}
    entries[str(first)]['rel_path'] = str(first.relative_to(tmp_path))
    entries[str(first)]['BADS']['JUMPS'] = {'CHANS': {}}
    entries[str(second)]['BADS']['channels'] = ['MZC01']
    yaml_path.write_text(yaml.safe_dump(data))

    dataset.load()
    source = dataset.raw
    edited = source.copy().pick(['MZC01', 'MZC02'])
    edited.set_annotations(mne.Annotations(
        [0.5, 1.25, 2.0, 3.0, 3.25, 3.5], [0.1, 0.25, 0.5, 0.1, 0.1, 0.1],
        ['stim', 'BAD_jump', 'bAd_motion', 'BAD_', 'bad_  ', 'BAD motion']))
    subject.save_meg_bads(dataset.rel_path, edited, [np.str_('MZC02')], source)

    data = yaml.safe_load(yaml_path.read_text())
    entries = {entry['rel_path']: entry['BADS'] for entry in data['meg_list']}
    assert entries[str(first.relative_to(tmp_path))] == {
        'JUMPS': {'CHANS': {}},
        'channels': ['MZC02', 'MZC03'],
        'segments': [
            {'onset': 1.25, 'duration': 0.25, 'description': 'BAD_jump'},
            {'onset': 2.0, 'duration': 0.5, 'description': 'bAd_motion'},
        ],
    }
    assert entries[str(second)]['channels'] == ['MZC01']

    entries[str(first.relative_to(tmp_path))]['segments'].extend(
        {'onset': 3, 'duration': 0.25, 'description': label}
        for label in ['BAD_', 'BAD_  ', 'BAD motion', 'BAD boundary', None]
    )
    yaml_path.write_text(yaml.safe_dump(data))
    reloaded = load_megqa_file('01', tmp_path)
    dataset = next(item for item in reloaded.meg_list if item.rel_path == str(first))
    dataset.load()
    assert dataset.raw.info['bads'] == ['MZC02', 'MZC03']
    assert list(dataset.raw.annotations.description) == [
        'stim', 'BAD_jump', 'bAd_motion', 'BAD boundary']
    assert np.allclose(dataset.raw.annotations.onset - dataset.raw.first_time,
                       [0.5, 1.25, 2.0, 4.0])
    assert len(dataset.raw.get_data(reject_by_annotation='omit')[0]) == 425

    cleared = dataset.raw.copy().set_annotations(None)
    reloaded.save_meg_bads(dataset.rel_path, cleared, [], dataset.raw)
    reinitialize_megqa_files(tmp_path)
    dataset.load()
    assert dataset.raw.info['bads'] == []
    assert list(dataset.raw.annotations.description) == ['stim', 'BAD boundary']
    if extension == '.ds':
        assert (first / 'BadChannels').read_text() == 'MZC01\nMZC03\n'
        assert (first / 'bad.segments').read_text() == '0\t1.0\t1.2\n'


def test_megqa_stale_subject_save_preserves_latest_edits_and_clears(tmp_path):
    meg_dir = tmp_path / 'sub-01' / 'meg'
    meg_dir.mkdir(parents=True)
    (meg_dir / 'sub-01_task-rest_meg.ds').mkdir()
    reviewer = subject_bids_info('01', bids_root=tmp_path)
    stale = load_megqa_file('01', tmp_path)
    dataset, = reviewer.meg_list
    raw = mne.io.RawArray(np.zeros((1, 200)), mne.create_info(['MZC01'], 100),
                          verbose=False)
    edited = raw.copy().set_annotations(mne.Annotations([0.5], [0.1], ['Bad_motion']))
    reviewer.save_meg_bads(dataset.rel_path, edited, ['MZC01'], raw)

    stale.review_note = 'reviewed'
    stale.save(overwrite=True, preserve_meg_bads=True)
    saved = load_megqa_file('01', tmp_path)
    assert saved.review_note == 'reviewed'
    assert saved.meg_list[0].BADS['channels'] == ['MZC01']
    assert saved.meg_list[0].BADS['segments'][0]['description'] == 'Bad_motion'

    reviewer.save_meg_bads(dataset.rel_path, raw.copy(), [], raw)
    stale.save(overwrite=True, preserve_meg_bads=True)
    refreshed = reinitialize_megqa_files(tmp_path)['sub-01']
    assert refreshed.meg_list[0].BADS == {'channels': [], 'segments': []}


def test_concurrent_write_bads_preserves_both_runs(tmp_path):
    meg_dir = tmp_path / 'sub-01' / 'meg'
    meg_dir.mkdir(parents=True)
    for run in ['01', '02']:
        (meg_dir / f'sub-01_task-rest_run-{run}_meg.ds').mkdir()
    subject_bids_info('01', bids_root=tmp_path)
    reviewers = [load_megqa_file('01', tmp_path) for _ in range(2)]
    start = Barrier(2, timeout=5)

    def save_run(index):
        subject = reviewers[index]
        dataset = sorted(subject.meg_list, key=lambda item: item.rel_path)[index]
        channel = f'MZC0{index + 1}'
        raw = mne.io.RawArray(np.zeros((1, 200)), mne.create_info([channel], 100),
                              verbose=False)
        start.wait()
        subject.save_meg_bads(dataset.rel_path, raw.copy(), [channel], raw)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(save_run, range(2)))

    saved = load_megqa_file('01', tmp_path)
    datasets = sorted(saved.meg_list, key=lambda item: item.rel_path)
    assert [dataset.BADS['channels'] for dataset in datasets] == [['MZC01'], ['MZC02']]


def test_yaml_round_trip_preserves_editable_and_extension_fields(tmp_path):
    bids_root = tmp_path / 'bids'
    meg_dir = bids_root / 'sub-01' / 'meg'
    meg_dir.mkdir(parents=True)
    (meg_dir / 'sub-01_task-rest_meg.ds').mkdir()

    bids_info = _subject_bids_info('01', bids_root=bids_root)
    bids_info.review_note = 'check movement'
    bids_info.current_meg_dset = object()
    bids_info.meg_list[0].chan_power = np.array([1.5, 2.5])
    bids_info.meg_list[0].BADS = {
        'JUMPS': {'CHANS': {'MZC01': np.int64(12)},
                  'TSTEP': np.array([12, 24])},
    }
    bids_info.meg_list[0].psd = object()
    bids_info.save(overwrite=True)

    yaml_path = bids_root / 'derivatives' / 'megQA' / 'sub-01.yml'
    data = yaml.safe_load(yaml_path.read_text())
    assert data['review_note'] == 'check movement'
    assert data['meg_list'][0]['chan_power'] == [1.5, 2.5]
    assert 'current_meg_dset' not in data
    assert 'psd' not in data['meg_list'][0]

    data['review_note'] = 'approved by hand'
    data['future_field'] = {'enabled': True}
    del data['deriv_project']
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False))
    loaded = subject_bids_info('01', bids_root=bids_root)

    assert loaded.review_note == 'approved by hand'
    assert loaded.future_field == {'enabled': True}
    assert np.array_equal(loaded.meg_list[0].chan_power, [1.5, 2.5])
    assert np.array_equal(
        loaded.meg_list[0].BADS['JUMPS']['TSTEP'], [12, 24])
    assert not hasattr(loaded, 'current_meg_dset')
    assert not hasattr(loaded.meg_list[0], 'psd')

    loaded.save(overwrite=True)
    resaved = yaml.safe_load(yaml_path.read_text())
    assert resaved['future_field'] == {'enabled': True}
    assert resaved['deriv_project'] == 'nihmeg'


def test_yaml_load_does_not_rescan_subject_tree(tmp_path, monkeypatch):
    bids_root = tmp_path / 'bids'
    meg_dir = bids_root / 'sub-01' / 'meg'
    meg_dir.mkdir(parents=True)
    (meg_dir / 'sub-01_task-rest_meg.ds').mkdir()

    subject_bids_info('01', bids_root=bids_root)

    def fail_if_initialized(*args, **kwargs):
        raise AssertionError('YAML loading must not rescan the BIDS tree')

    monkeypatch.setattr(_subject_bids_info, '__init__', fail_if_initialized)
    loaded = subject_bids_info('01', bids_root=bids_root)

    assert loaded.subject == 'sub-01'
    assert [item.fname for item in loaded.meg_list] == [
        'sub-01_task-rest_meg.ds']


def test_megqa_yaml_loader_is_safe(tmp_path):
    bids_root = tmp_path / 'bids'
    (bids_root / 'sub-01').mkdir(parents=True)
    yaml_path = bids_root / 'derivatives' / 'megQA' / 'sub-01.yml'
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text(
        '!!python/object/apply:builtins.str [unsafe]\n')

    with pytest.raises(ValueError, match=r'sub-01\.yml'):
        subject_bids_info('01', bids_root=bids_root)


def test_megqa_yaml_loader_falls_back_to_python_loader(
        tmp_path, monkeypatch):
    bids_root = tmp_path / 'bids'
    (bids_root / 'sub-01').mkdir(parents=True)
    subject_bids_info('01', bids_root=bids_root)
    monkeypatch.setattr(
        bids_interface, '_YAML_SAFE_LOADER', yaml.SafeLoader)

    loaded = subject_bids_info('01', bids_root=bids_root)

    assert loaded.subject == 'sub-01'


def test_hand_edited_mri_selection_refreshes_derived_fields(tmp_path):
    bids_root = tmp_path / 'bids'
    anat_dir = bids_root / 'sub-01' / 'anat'
    anat_dir.mkdir(parents=True)
    for name in ('sub-01_acq-a_T1w.nii', 'sub-01_acq-b_T1w.nii'):
        mri = anat_dir / name
        mri.touch()
        mri.with_suffix('.json').write_text(json.dumps({
            'AnatomicalLandmarkCoordinates': {
                'LPA': [0, 0, 0],
                'NAS': [0, 0, 0],
                'RPA': [0, 0, 0],
            },
        }))

    subject_bids_info('01', bids_root=bids_root)
    yaml_path = bids_root / 'derivatives' / 'megQA' / 'sub-01.yml'
    data = yaml.safe_load(yaml_path.read_text())
    selected = anat_dir / 'sub-01_acq-b_T1w.nii'
    data['mri'] = str(selected)
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False))

    loaded = subject_bids_info('01', bids_root=bids_root)

    assert loaded.mri == str(selected)
    assert loaded.mri_json == str(selected.with_suffix('.json'))
    assert loaded.mri_json_qa == 'GOOD'


def test_legacy_pickle_is_migrated_and_retained(tmp_path):
    bids_root = tmp_path / 'bids'
    meg_dir = bids_root / 'sub-01' / 'meg'
    meg_dir.mkdir(parents=True)
    (meg_dir / 'sub-01_task-rest_meg.ds').mkdir()

    bids_info = _subject_bids_info('01', bids_root=bids_root)
    bids_info.mri = 'legacy-selection.nii'
    pickle_path = bids_root / 'derivatives' / 'megQA' / 'sub-01.pkl'
    pickle_path.parent.mkdir(parents=True)
    with pickle_path.open('wb') as fid:
        dill.dump(bids_info, fid)

    loaded = subject_bids_info('01', bids_root=bids_root)
    yaml_path = pickle_path.with_suffix('.yml')

    assert loaded.mri == 'legacy-selection.nii'
    assert yaml_path.is_file()
    assert pickle_path.is_file()
    assert yaml.safe_load(yaml_path.read_text())['mri'] == 'legacy-selection.nii'

    yaml_data = yaml.safe_load(yaml_path.read_text())
    yaml_data['mri'] = 'yaml-selection.nii'
    yaml_path.write_text(yaml.safe_dump(yaml_data, sort_keys=False))
    assert subject_bids_info('01', bids_root=bids_root).mri == 'yaml-selection.nii'


def test_pickle_named_reinitialize_alias_writes_yaml(tmp_path):
    bids_root = tmp_path / 'bids'
    (bids_root / 'sub-01').mkdir(parents=True)

    rebuilt = reinitialize_megqa_pickles(bids_root)

    assert list(rebuilt) == ['sub-01']
    assert (bids_root / 'derivatives' / 'megQA' / 'sub-01.yml').is_file()


def test_invalid_yaml_reports_its_filename(tmp_path):
    bids_root = tmp_path / 'bids'
    (bids_root / 'sub-01').mkdir(parents=True)
    yaml_path = bids_root / 'derivatives' / 'megQA' / 'sub-01.yml'
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text('- not\n- a mapping\n')

    with pytest.raises(ValueError, match=r'sub-01\.yml'):
        subject_bids_info('01', bids_root=bids_root)


@pytest.mark.parametrize(
    ('contents', 'expected'),
    [
        (b'', ''),
        (b'only line', 'only line'),
        (b'first line\nlast line\n', 'last line'),
        (b'first line\r\nlast line\r\n', 'last line'),
        (b'x' * 5000 + b'\nfinal line', 'final line'),
        (b'x\n' + b'y' * 5000, 'y' * 5000),
    ],
)
def test_read_last_line(tmp_path, contents, expected):
    logfile = tmp_path / 'recon-all.log'
    logfile.write_bytes(contents)

    assert bids_interface._read_last_line(logfile) == expected


@pytest.mark.parametrize(
    ('last_line', 'expected_success'),
    [
        ('recon-all finished without error', True),
        ('recon-all failed', False),
    ],
)
def test_fs_recon_status_uses_last_log_line(
        tmp_path, last_line, expected_success):
    subjects_dir = tmp_path / 'subjects'
    scripts_dir = subjects_dir / 'sub-01' / 'scripts'
    scripts_dir.mkdir(parents=True)
    logfile = scripts_dir / 'recon-all.log'
    logfile.write_text(('earlier output\n' * 10000) + last_line + '\n')

    bids_info = _subject_bids_info.__new__(_subject_bids_info)
    bids_info.subject = 'sub-01'
    bids_info.subjects_dir = str(subjects_dir)

    status = bids_info.check_fs_recon()

    assert status['fs_started'] is True
    assert status['fs_success'] is expected_success
