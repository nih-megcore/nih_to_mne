#!/usr/bin/env python3

import importlib
import os
import logging
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import nih2mne
import pytest
import yaml

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from nih2mne.GUI import dataset_gui


BIDS_CREATOR_MODULE = (
    'nih2mne.GUI.templates.bids_creator_gui_control_functions'
)


@pytest.fixture(autouse=True)
def isolate_config_module():
    missing = object()
    original_module = sys.modules.pop('nih2mne.config', missing)
    original_attribute = nih2mne.__dict__.pop('config', missing)
    original_bids_creator = sys.modules.pop(BIDS_CREATOR_MODULE, missing)
    original_log_level = logging.getLogger().level
    yield
    logging.getLogger().setLevel(original_log_level)
    sys.modules.pop('nih2mne.config', None)
    nih2mne.__dict__.pop('config', None)
    if original_module is not missing:
        sys.modules['nih2mne.config'] = original_module
    if original_attribute is not missing:
        nih2mne.config = original_attribute
    sys.modules.pop(BIDS_CREATOR_MODULE, None)
    if original_bids_creator is not missing:
        sys.modules[BIDS_CREATOR_MODULE] = original_bids_creator


@pytest.fixture(scope='module')
def qapp():
    app = dataset_gui.QtWidgets.QApplication.instance()
    if app is None:
        app = dataset_gui.QtWidgets.QApplication([])
    return app


def _write_defaults(path, bids_root, zfill_run=2, zfill_ses=2):
    defaults = {
        'BIDS_gen': {
            'bids_root': bids_root,
            'bids_session': None,
            'bids_session_list': [None],
            'meg_dir': None,
            'mri_dir': None,
            'coreg_type': 'Brainsight',
            'anonymize': 'N',
            'crop_zeros': 'N',
            'emptyroom': 'N',
            'run_rank_reorder': 'Y',
            'zfill_run': zfill_run,
            'zfill_ses': zfill_ses,
        }
    }
    path.write_text(yaml.safe_dump(defaults), encoding='utf-8')


def _run_dict():
    return {
        'anonymize': False,
        'subjid_input': 'MEGHASH',
        'bids_id': '01',
        'bids_dir': '/tmp/bids',
        'bids_session': '02',
        'meg_dataset_list': [
            '/tmp/MEGHASH_task_20260101_01.ds',
            '/tmp/MEGHASH_task_20260101_02.ds',
        ],
        'mri_none': False,
        'mri_bsight': '/tmp/mri.nii.gz',
        'mri_elec': '/tmp/electrodes.txt',
        'mri_brik': False,
        'crop_zeros': True,
        'include_empty_room': False,
        'run_rank_reorder': False,
    }


def _load_bids_creator(
        tmp_path, monkeypatch, zfill_run=2, zfill_ses=2):
    config_path = tmp_path / 'defaults.yml'
    _write_defaults(
        config_path,
        '/config/bids',
        zfill_run=zfill_run,
        zfill_ses=zfill_ses,
    )
    monkeypatch.setenv('HOME', str(tmp_path))
    dataset_gui._initialize_config(config_path)
    sys.modules.pop(BIDS_CREATOR_MODULE, None)
    return importlib.import_module(BIDS_CREATOR_MODULE)


def _make_dataset_tile(
        tmp_path, monkeypatch, qapp, trig_files, noqa_tasks=()):
    config_path = tmp_path / 'defaults.yml'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)
    trig_dir = tmp_path / 'megcore' / 'trigproc'
    trig_dir.mkdir(parents=True, exist_ok=True)
    config.TRIG_FILE_LOC = str(trig_dir)
    for filename in trig_files:
        (trig_dir / filename).write_text('marker == 1\n', encoding='utf-8')
    if noqa_tasks:
        (trig_dir / 'noqa.qa').write_text(
            '\n'.join(noqa_tasks) + '\n',
            encoding='utf-8',
        )

    def load_meg(tile):
        tile.raw = SimpleNamespace(times=[0, 10], annotations=[])

    monkeypatch.setattr(dataset_gui.InputDatasetTile, 'load_meg', load_meg)
    monkeypatch.setattr(
        dataset_gui.InputDatasetTile,
        '_compute_movement',
        lambda tile: setattr(tile, 'head_movement', 0.1),
    )

    def check_trailing_zeros(tile):
        tile.early_termination = False

    monkeypatch.setattr(
        dataset_gui.InputDatasetTile,
        '_check_trailing_zeros',
        check_trailing_zeros,
    )
    return dataset_gui.InputDatasetTile(
        fname='/data/SUBJ_hariri_20260101_001.ds'
    )


def _wait_for(qapp, predicate, timeout=3):
    """Process Qt events until an asynchronous GUI condition is true."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    qapp.processEvents()
    assert predicate()


def _movement_dframe():
    return dataset_gui.pd.DataFrame([
        {
            'hz_val': 'hz',
            'trial': '1',
            'lpa_x': 100, 'lpa_y': 101, 'lpa_z': 102,
            'rpa_x': 103, 'rpa_y': 104, 'rpa_z': 105,
            'nas_x': 106, 'nas_y': 107, 'nas_z': 108,
        },
        {
            'hz_val': 'hz',
            'trial': '2',
            'lpa_x': 1, 'lpa_y': 2, 'lpa_z': 3,
            'rpa_x': 4, 'rpa_y': 5, 'rpa_z': 6,
            'nas_x': 7, 'nas_y': 8, 'nas_z': 9,
        },
        {
            'hz_val': 'hz2',
            'trial': '1',
            'lpa_x': 1.1, 'lpa_y': 2.1, 'lpa_z': 3.1,
            'rpa_x': 4.1, 'rpa_y': 5.1, 'rpa_z': 6.1,
            'nas_x': 7.1, 'nas_y': 8.1, 'nas_z': 9.1,
        },
    ])


def test_write_movement_file_uses_assessment_rows(tmp_path):
    dataset_path = tmp_path / 'recording.ds'
    dataset_path.mkdir()

    created = dataset_gui._write_movement_file(
        dataset_path,
        _movement_dframe(),
        0.25,
    )

    assert created is True
    assert (dataset_path / 'movement.txt').read_text(encoding='utf-8') == (
        'movement=0.25\n'
        'hz1_lpa=[1.0, 2.0, 3.0]\n'
        'hz1_rpa=[4.0, 5.0, 6.0]\n'
        'hz1_nas=[7.0, 8.0, 9.0]\n'
        'hz2_lpa=[1.1, 2.1, 3.1]\n'
        'hz2_rpa=[4.1, 5.1, 6.1]\n'
        'hz2_nas=[7.1, 8.1, 9.1]\n'
    )


def test_write_movement_file_preserves_existing_file(tmp_path):
    dataset_path = tmp_path / 'recording.ds'
    dataset_path.mkdir()
    movement_path = dataset_path / 'movement.txt'
    movement_path.write_text('existing assessment\n', encoding='utf-8')

    created = dataset_gui._write_movement_file(
        dataset_path,
        dframe=None,
        movement=0.25,
    )

    assert created is False
    assert movement_path.read_text(encoding='utf-8') == 'existing assessment\n'


def test_compute_movement_creates_assessment_file(tmp_path, monkeypatch):
    dataset_path = tmp_path / 'recording.ds'
    (dataset_path / 'hz.ds').mkdir(parents=True)
    (dataset_path / 'hz2.ds').mkdir()
    tile = SimpleNamespace(fname=str(dataset_path))
    monkeypatch.setattr(dataset_gui.shutil, 'which', lambda _name: '/ctf/bin')
    monkeypatch.setattr(
        dataset_gui,
        'get_localizer_dframe',
        lambda _fname: _movement_dframe(),
    )
    monkeypatch.setattr(
        dataset_gui,
        'compute_movement',
        lambda _dframe: {'Max': 0.25},
    )

    dataset_gui.InputDatasetTile._compute_movement(tile)

    assert tile.head_movement == 0.25
    assert (dataset_path / 'movement.txt').is_file()


def test_compute_movement_keeps_value_when_file_write_fails(
        tmp_path, monkeypatch, caplog):
    dataset_path = tmp_path / 'recording.ds'
    (dataset_path / 'hz.ds').mkdir(parents=True)
    (dataset_path / 'hz2.ds').mkdir()
    tile = SimpleNamespace(fname=str(dataset_path))
    monkeypatch.setattr(dataset_gui.shutil, 'which', lambda _name: '/ctf/bin')
    monkeypatch.setattr(
        dataset_gui,
        'get_localizer_dframe',
        lambda _fname: _movement_dframe(),
    )
    monkeypatch.setattr(
        dataset_gui,
        'compute_movement',
        lambda _dframe: {'Max': 0.25},
    )
    monkeypatch.setattr(
        dataset_gui,
        '_write_movement_file',
        lambda *_args: (_ for _ in ()).throw(OSError('read-only dataset')),
    )

    with caplog.at_level(logging.WARNING, logger=dataset_gui.logger.name):
        dataset_gui.InputDatasetTile._compute_movement(tile)

    assert tile.head_movement == 0.25
    assert 'Could not write movement assessment' in caplog.text


def test_compute_movement_failure_does_not_write_file(tmp_path, monkeypatch):
    dataset_path = tmp_path / 'recording.ds'
    (dataset_path / 'hz.ds').mkdir(parents=True)
    (dataset_path / 'hz2.ds').mkdir()
    tile = SimpleNamespace(fname=str(dataset_path))
    writes = []
    monkeypatch.setattr(dataset_gui.shutil, 'which', lambda _name: '/ctf/bin')
    monkeypatch.setattr(
        dataset_gui,
        'get_localizer_dframe',
        lambda _fname: (_ for _ in ()).throw(OSError('bad localizer')),
    )
    monkeypatch.setattr(
        dataset_gui,
        '_write_movement_file',
        lambda *_args: writes.append(_args),
    )

    dataset_gui.InputDatasetTile._compute_movement(tile)

    assert tile.head_movement == 'Mvt - Hz Read Error'
    assert writes == []
    assert not (dataset_path / 'movement.txt').exists()


def test_parser_accepts_config_option(tmp_path):
    trigproc = tmp_path / 'trigproc'
    dataset_folder = tmp_path / 'datasets'
    trigproc.mkdir()
    dataset_folder.mkdir()
    args = dataset_gui._get_parser().parse_args(
        [
            '-config', 'custom.yml',
            '-bids_root', '/data/bids',
            '-log', '/tmp/bids.log',
            '-rundict', 'RUNDICT: {}',
            '-trigproc', str(trigproc),
            '-open_folder', str(dataset_folder),
        ]
    )

    assert args.config == 'custom.yml'
    assert args.bids_root == '/data/bids'
    assert args.log == '/tmp/bids.log'
    assert args.rundict == 'RUNDICT: {}'
    assert args.trigproc == str(trigproc.resolve())
    assert args.open_folder == str(dataset_folder.resolve())


def test_parser_disables_startup_folder_by_default():
    args = dataset_gui._get_parser().parse_args([])

    assert args.trigproc is None
    assert args.open_folder is False


@pytest.mark.parametrize('trigfile', ['MID_v2.py', 'MID_v2.sh'])
def test_trigger_processing_passes_trigproc_to_child(
        tmp_path, monkeypatch, trigfile):
    trigproc = tmp_path / 'custom-trigproc'
    trigproc.mkdir()
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(dataset_gui.subprocess, 'run', fake_run)
    monkeypatch.setattr(dataset_gui, '_load_meg_file', lambda _fname: 'raw')
    monkeypatch.delenv('NIH2MNE_TRIGPROC_DIR', raising=False)

    assert dataset_gui._run_trigger_processing(
        'recording.ds', str(trigproc), trigfile
    ) == (True, 'raw')
    cmd, kwargs = calls[0]
    assert cmd[-2:] == [str(trigproc / trigfile), 'recording.ds']
    assert kwargs['env']['NIH2MNE_TRIGPROC_DIR'] == str(trigproc)
    assert 'NIH2MNE_TRIGPROC_DIR' not in os.environ


def test_parser_rejects_missing_command_line_directories(tmp_path):
    parser = dataset_gui._get_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(['-trigproc', str(tmp_path / 'missing')])
    with pytest.raises(SystemExit):
        parser.parse_args(['-open_folder', str(tmp_path / 'missing')])


def test_open_folder_help_warns_about_large_dataset_folders():
    help_text = dataset_gui._get_parser().format_help()
    normalized_help = ' '.join(help_text.split())

    assert '-open_folder PATH' in help_text
    assert 'Use this option with caution' in normalized_help


def test_find_dataset_entries_is_immediate_case_insensitive_and_sorted(
        tmp_path):
    (tmp_path / 'zeta.ds').mkdir()
    (tmp_path / 'Alpha.DS').write_text('', encoding='utf-8')
    (tmp_path / 'ignore.txt').write_text('', encoding='utf-8')
    nested = tmp_path / 'nested'
    nested.mkdir()
    (nested / 'hidden.ds').mkdir()

    entries = dataset_gui._find_dataset_entries(tmp_path)

    assert entries == (
        str(tmp_path / 'Alpha.DS'),
        str(tmp_path / 'zeta.ds'),
    )


def test_startup_folder_confirmation_is_required_only_over_ten(
        monkeypatch):
    confirmations = []
    monkeypatch.setattr(
        dataset_gui,
        '_confirm_large_dataset_load',
        lambda parent, folder, count: confirmations.append(
            (parent, folder, count)
        ) or False,
    )

    assert dataset_gui._approve_startup_dataset_load(
        'window', '/data', 10
    )
    assert confirmations == []
    assert not dataset_gui._approve_startup_dataset_load(
        'window', '/data', 11
    )
    assert confirmations == [('window', '/data', 11)]


def test_trigger_directory_override_controls_tile_file_matching(
        tmp_path, qapp):
    trigproc = tmp_path / 'custom-trigproc'
    trigproc.mkdir()
    (trigproc / 'hariri_v3.py').write_text('', encoding='utf-8')
    (trigproc / 'hariri_v3.qa').write_text('', encoding='utf-8')
    (trigproc / 'noqa.qa').write_text('HaRiRi\n', encoding='utf-8')
    prepared = dataset_gui._PreparedDataset(
        fname='/data/SUBJ_hariri_20260101_001.ds',
        raw=SimpleNamespace(times=[0, 10], annotations=[]),
        head_movement=0.1,
        early_termination=False,
    )

    tile = dataset_gui.InputDatasetTile(
        fname=prepared.fname,
        prepared=prepared,
        trigfile_dir=str(trigproc),
    )
    try:
        assert tile.trigfile_dir == str(trigproc)
        assert tile.ui.ProcFileComboBox.currentText() == 'hariri_v3.py'
        assert tile._qa_file == str(trigproc / 'hariri_v3.qa')
        assert tile._ignore_encode_qa
    finally:
        tile.close()


def test_cli_config_takes_precedence_over_environment(tmp_path, monkeypatch):
    env_config = tmp_path / 'environment.yml'
    cli_config = tmp_path / 'command-line.yml'
    _write_defaults(env_config, '/environment/bids')
    _write_defaults(cli_config, '/command-line/bids')
    monkeypatch.setenv('MEGCORE_DEFAULTS_FNAME', str(env_config))
    monkeypatch.setenv('HOME', str(tmp_path))

    config = dataset_gui._initialize_config(cli_config)

    assert Path(config._get_defaults_fname()) == cli_config
    assert config.DEFAULTS['BIDS_gen']['bids_root'] == '/command-line/bids'
    assert Path(os.environ['MEGCORE_DEFAULTS_FNAME']) == cli_config


def test_environment_config_is_used_without_cli_option(tmp_path, monkeypatch):
    env_config = tmp_path / 'environment.yml'
    _write_defaults(env_config, '/environment/bids')
    monkeypatch.setenv('MEGCORE_DEFAULTS_FNAME', str(env_config))
    monkeypatch.setenv('HOME', str(tmp_path))

    config = dataset_gui._initialize_config()

    assert Path(config._get_defaults_fname()) == env_config
    assert config.DEFAULTS['BIDS_gen']['bids_root'] == '/environment/bids'


def test_missing_config_can_be_created(tmp_path, monkeypatch):
    config_path = tmp_path / 'new' / 'defaults.yml'
    monkeypatch.setenv('HOME', str(tmp_path))

    config = dataset_gui._initialize_config(
        config_path, input_func=lambda _prompt: 'yes'
    )

    assert config_path.is_file()
    assert yaml.safe_load(config_path.read_text(encoding='utf-8')) == config.DEFAULTS


def test_missing_config_decline_leaves_filesystem_unchanged(tmp_path):
    config_path = tmp_path / 'new' / 'defaults.yml'

    with pytest.raises(dataset_gui._ConfigCreationDeclined):
        dataset_gui._initialize_config(
            config_path, input_func=lambda _prompt: ''
        )

    assert not config_path.parent.exists()


def test_config_path_must_be_a_file(tmp_path):
    with pytest.raises(ValueError, match='is not a file'):
        dataset_gui._initialize_config(tmp_path)


def test_invalid_confirmation_response_reprompts(tmp_path, capsys):
    config_path = tmp_path / 'defaults.yml'
    responses = iter(['maybe', 'no'])

    with pytest.raises(dataset_gui._ConfigCreationDeclined):
        dataset_gui._initialize_config(
            config_path, input_func=lambda _prompt: next(responses)
        )

    assert "Please answer 'yes' or 'no'." in capsys.readouterr().out


def test_bids_root_without_explicit_config_is_session_override(
        tmp_path, monkeypatch):
    config_path = tmp_path / 'defaults.yml'
    bids_root = tmp_path / 'command-line-bids'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('MEGCORE_DEFAULTS_FNAME', str(config_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config()

    dataset_gui._configure_bids_root(config, bids_root=bids_root)

    assert config.DEFAULTS['BIDS_gen']['bids_root'] == str(bids_root)
    saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    assert saved['BIDS_gen']['bids_root'] == '/config/bids'


def test_bids_root_can_be_written_to_explicit_config(tmp_path, monkeypatch):
    config_path = tmp_path / 'defaults.yml'
    bids_root = tmp_path / 'command-line-bids'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)

    dataset_gui._configure_bids_root(
        config,
        bids_root=bids_root,
        config_fname=config_path,
        input_func=lambda _prompt: 'write',
    )

    saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    assert saved['BIDS_gen']['bids_root'] == str(bids_root)
    assert config.DEFAULTS['BIDS_gen']['bids_root'] == str(bids_root)


def test_bids_root_can_defer_to_explicit_config(tmp_path, monkeypatch):
    config_path = tmp_path / 'defaults.yml'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)

    dataset_gui._configure_bids_root(
        config,
        bids_root=tmp_path / 'command-line-bids',
        config_fname=config_path,
        input_func=lambda _prompt: 'config',
    )

    saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    assert saved['BIDS_gen']['bids_root'] == '/config/bids'
    assert config.DEFAULTS['BIDS_gen']['bids_root'] == '/config/bids'


def test_invalid_bids_root_choice_reprompts(tmp_path, monkeypatch, capsys):
    config_path = tmp_path / 'defaults.yml'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)
    responses = iter(['maybe', 'config'])

    dataset_gui._configure_bids_root(
        config,
        bids_root=tmp_path / 'command-line-bids',
        config_fname=config_path,
        input_func=lambda _prompt: next(responses),
    )

    assert "Please answer 'write' or 'config'." in capsys.readouterr().out


def _remove_log_handler(log_path):
    resolved_path = Path(log_path).expanduser().resolve()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        if not isinstance(handler, logging.FileHandler):
            continue
        if Path(handler.baseFilename).resolve() == resolved_path:
            root_logger.removeHandler(handler)
            handler.close()


def test_logging_config_is_synchronized_into_existing_defaults(
        tmp_path, monkeypatch):
    config_path = tmp_path / 'defaults.yml'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))

    config = dataset_gui._initialize_config(config_path)

    assert config.DEFAULTS['logging'] == {'meg_dataset_gui': None}
    saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    assert saved['logging'] == {'meg_dataset_gui': None}


def test_prompted_log_path_can_be_persisted(tmp_path, monkeypatch):
    config_path = tmp_path / 'defaults.yml'
    log_path = '~/project-logs/bids_conversion.log'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)
    responses = iter([log_path, 'yes'])

    try:
        resolved = dataset_gui._configure_logging(
            config,
            input_func=lambda _prompt: next(responses),
        )

        assert resolved == tmp_path / 'project-logs' / 'bids_conversion.log'
        saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        assert saved['logging']['meg_dataset_gui'] == log_path
    finally:
        _remove_log_handler(tmp_path / 'project-logs' / 'bids_conversion.log')


def test_prompted_default_log_path_can_remain_session_only(
        tmp_path, monkeypatch):
    config_path = tmp_path / 'defaults.yml'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)
    responses = iter(['', 'no'])
    expected = tmp_path / 'megcore' / 'logging' / 'bids_conversion.log'

    try:
        resolved = dataset_gui._configure_logging(
            config,
            input_func=lambda _prompt: next(responses),
        )

        assert resolved == expected
        assert expected.is_file()
        saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        assert saved['logging']['meg_dataset_gui'] is None
    finally:
        _remove_log_handler(expected)


def test_command_log_overrides_config_without_prompting(tmp_path, monkeypatch):
    config_path = tmp_path / 'defaults.yml'
    configured_log = tmp_path / 'configured.log'
    command_log = tmp_path / 'command.log'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)
    config.DEFAULTS['logging']['meg_dataset_gui'] = str(configured_log)

    try:
        resolved = dataset_gui._configure_logging(
            config,
            command_log=command_log,
            input_func=lambda _prompt: pytest.fail('unexpected prompt'),
        )

        assert resolved == command_log
        saved = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        assert saved['logging']['meg_dataset_gui'] is None
    finally:
        _remove_log_handler(command_log)


def test_configured_log_path_suppresses_prompt_and_records_messages(
        tmp_path, monkeypatch):
    config_path = tmp_path / 'defaults.yml'
    log_path = tmp_path / 'configured.log'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)
    config.DEFAULTS['logging']['meg_dataset_gui'] = str(log_path)

    try:
        dataset_gui._configure_logging(
            config,
            input_func=lambda _prompt: pytest.fail('unexpected prompt'),
        )
        logging.getLogger('nih2mne.test').info('test logging message')
        for handler in logging.getLogger().handlers:
            handler.flush()

        assert 'test logging message' in log_path.read_text(encoding='utf-8')
    finally:
        _remove_log_handler(log_path)


def test_logging_initialization_deduplicates_shared_path(tmp_path):
    log_path = tmp_path / 'shared.log'

    try:
        dataset_gui._initialize_file_logging(log_path)
        dataset_gui._initialize_file_logging(log_path)

        matching_handlers = [
            handler for handler in logging.getLogger().handlers
            if isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == log_path
        ]
        assert len(matching_handlers) == 1
    finally:
        _remove_log_handler(log_path)


def test_logging_rejects_directory_as_logfile(tmp_path):
    with pytest.raises(ValueError, match='is not a file'):
        dataset_gui._initialize_file_logging(tmp_path)


def test_bids_creator_dialogs_use_qt_default_options(
        tmp_path, monkeypatch):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    calls = {}

    def get_open_file_name(*args, **kwargs):
        calls['file'] = (args, kwargs)
        return '/data/electrodes.txt', '*.txt'

    def get_existing_directory(*args, **kwargs):
        calls['directory'] = (args, kwargs)
        return '/data/bids'

    monkeypatch.setattr(
        bids_creator.QtWidgets.QFileDialog,
        'getOpenFileName',
        get_open_file_name,
    )
    monkeypatch.setattr(
        bids_creator.QtWidgets.QFileDialog,
        'getExistingDirectory',
        get_existing_directory,
    )

    file_name = bids_creator.BIDS_MainWindow.open_file_dialog(
        object(), file_filters='*.txt', default_dir='/data'
    )
    directory = bids_creator.BIDS_MainWindow.open_folder_dialog(
        object(), default_dir='/data'
    )

    assert file_name == '/data/electrodes.txt'
    assert directory == '/data/bids'
    assert calls['file'][1] == {}
    assert calls['directory'][1] == {}


def test_bids_creator_uses_configured_session_and_run_padding(
        tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(
        tmp_path,
        monkeypatch,
        zfill_run=4,
        zfill_ses=3,
    )
    meg_fname = '/tmp/MEGHASH_test_20260101_01.ds'
    window = bids_creator.BIDS_MainWindow(
        bids_id='sub-01',
        meg_dsets=[meg_fname],
    )
    window.opts.update(
        bids_dir='/tmp/bids',
        bids_session='03',
        mri_bsight='/tmp/mri.nii.gz',
        mri_brik=False,
    )

    try:
        assert window.opts['bids_id'] == '01'
        assert window.ui.te_BIDS_id.toPlainText() == '01'
        window._make_task_dict(run_rank_reorder=True)
        window._make_anat_dict()

        assert window.io_mapping[meg_fname]['run'] == '0001'
        assert str(window.io_mapping[meg_fname]['bidspath'].fpath) == (
            '/tmp/bids/sub-01/ses-003/meg/'
            'sub-01_ses-003_task-test_run-0001_meg.ds'
        )
        assert str(
            window.anat_io_mapping['/tmp/mri.nii.gz']['bidspath'].fpath
        ) == (
            '/tmp/bids/sub-01/ses-003/anat/'
            'sub-01_ses-003_run-0001_T1w.nii.gz'
        )
        assert window.opts['bids_session'] == '03'
    finally:
        window.close()


def test_bids_creator_normalizes_typed_subject_prefix(
        tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    window = bids_creator.BIDS_MainWindow()

    try:
        window.ui.te_BIDS_id.setPlainText('sub-A1')

        assert window.opts['bids_id'] == 'A1'
        bids_path = window._get_bids_path(task='rest', run=1)
        assert bids_path.subject == 'A1'
        assert 'sub-A1' in str(bids_path.fpath)
    finally:
        window.close()


def test_output_check_reports_invalid_entity_without_raising(
        tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    window = bids_creator.BIDS_MainWindow(
        bids_id='A-1',
        meg_dsets=['/tmp/MEGHASH_rest_20260101_01.ds'],
    )
    critical_messages = []
    monkeypatch.setattr(
        bids_creator.QtWidgets.QMessageBox,
        'critical',
        lambda *args: critical_messages.append(args),
    )

    try:
        assert window._action_pb_CheckOutputs() is False
        assert window.io_mapping == {}
        assert window.anat_io_mapping == {}
        assert len(critical_messages) == 1
        assert critical_messages[0][1] == 'BIDS Output Check Failed'
        assert 'Unallowed' in critical_messages[0][2]
        assert 'Could not construct BIDS outputs' in (
            window.ui.statusbar.currentMessage()
        )
    finally:
        window.close()


def test_rundict_round_trip_accepts_full_log_line(tmp_path, monkeypatch):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    run_dict = _run_dict()

    serialized = bids_creator.serialize_run_dict(run_dict)
    restored = bids_creator.parse_run_dict(
        '2026-09-25 10:30:00 - INFO - bids.gui - RUNDICT: '
        f'{serialized}'
    )

    assert '\n' not in serialized
    assert restored == run_dict
    assert bids_creator.parse_run_dict(serialized) == run_dict


@pytest.mark.parametrize(
    'mutation, match',
    [
        (lambda value: value.pop('bids_id'), 'missing required keys'),
        (lambda value: value.update(extra='value'), 'unknown keys'),
        (lambda value: value.update(anonymize='yes'), 'must be true or false'),
        (lambda value: value.update(meg_dataset_list='dataset.ds'),
         'must be a list of strings'),
    ],
)
def test_rundict_validation_rejects_invalid_records(
        tmp_path, monkeypatch, mutation, match):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    run_dict = _run_dict()
    mutation(run_dict)

    with pytest.raises(ValueError, match=match):
        bids_creator.validate_run_dict(run_dict)


def test_rundict_restores_bids_creator_controls(
        tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    window = bids_creator.BIDS_MainWindow(run_dict=_run_dict())

    try:
        assert window.opts == _run_dict()
        assert window.ui.pb_LoadRunDict.text() == 'Load RUNDICT'
        assert window.ui.te_meghash.toPlainText() == 'MEGHASH'
        assert window.ui.te_BIDS_id.toPlainText() == '01'
        assert window.ui.te_bids_dir.toPlainText() == '/tmp/bids'
        assert window.ui.cb_Bids_Session.currentText() == '02'
        assert window.ui.list_fname_conversion.count() == 2
        assert window.ui.te_brainsight_mri.toPlainText() == '/tmp/mri.nii.gz'
        assert window.ui.te_brainsight_elec.toPlainText() == '/tmp/electrodes.txt'
        assert window.ui.tab_Coreg.currentWidget() is window.ui.tab_BSight
        assert window.ui.cb_crop_zeros.isChecked()
        assert not window.ui.cb_emptyroom.isChecked()
    finally:
        window.close()


def test_load_rundict_action_populates_and_checks_outputs(
        tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    record = f'RUNDICT: {bids_creator.serialize_run_dict(_run_dict())}'
    window = bids_creator.BIDS_MainWindow()
    checked = []
    monkeypatch.setattr(
        bids_creator.QtWidgets.QInputDialog,
        'getMultiLineText',
        lambda *_args, **_kwargs: (record, True),
    )
    monkeypatch.setattr(
        window,
        'check_restored_outputs',
        lambda: checked.append(True),
    )

    try:
        window._action_load_rundict()

        assert window.opts == _run_dict()
        assert checked == [True]
    finally:
        window.close()


def test_invalid_pasted_rundict_does_not_change_controls(
        tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    window = bids_creator.BIDS_MainWindow()
    original_opts = dict(window.opts)
    warnings = []
    monkeypatch.setattr(
        bids_creator.QtWidgets.QInputDialog,
        'getMultiLineText',
        lambda *_args, **_kwargs: ('RUNDICT: {invalid}', True),
    )
    monkeypatch.setattr(
        bids_creator.QtWidgets.QMessageBox,
        'warning',
        lambda *args: warnings.append(args),
    )

    try:
        window._action_load_rundict()

        assert window.opts == original_opts
        assert len(warnings) == 1
    finally:
        window.close()


def test_run_logs_rundict_before_output_check_failure(
        tmp_path, monkeypatch, qapp, caplog):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    log_path = tmp_path / 'bids_conversion.log'
    dataset_gui._initialize_file_logging(log_path)
    window = bids_creator.BIDS_MainWindow(run_dict=_run_dict())
    completed = []
    window.conversion_finished.connect(lambda: completed.append(True))
    monkeypatch.setattr(
        window,
        '_action_pb_CheckOutputs',
        lambda: False,
    )

    try:
        with caplog.at_level(logging.INFO, logger=bids_creator.logger.name):
            assert window._action_pb_run() is False

        messages = [
            record.getMessage() for record in caplog.records
            if record.getMessage().startswith('RUNDICT: {')
        ]
        assert len(messages) == 1
        assert bids_creator.parse_run_dict(messages[0]) == _run_dict()
        for handler in logging.getLogger().handlers:
            handler.flush()
        log_lines = log_path.read_text(encoding='utf-8').splitlines()
        rundict_lines = [line for line in log_lines if 'RUNDICT:' in line]
        assert len(rundict_lines) == 1
        assert bids_creator.parse_run_dict(rundict_lines[0]) == _run_dict()
        assert completed == []
    finally:
        window.close()
        _remove_log_handler(log_path)


def test_run_reports_success_in_status_bar_and_final_terminal_line(
        tmp_path, monkeypatch, qapp, caplog, capsys):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    run_dict = _run_dict()
    run_dict.update(mri_none=True, mri_bsight=False, mri_elec=False)
    window = bids_creator.BIDS_MainWindow(run_dict=run_dict)
    completed = []
    window.conversion_finished.connect(lambda: completed.append(True))

    def prepare_outputs():
        window.io_mapping = {
            '/tmp/input.ds': {'bidspath': '/tmp/bids/output_meg.ds'}
        }
        return True

    monkeypatch.setattr(window, '_action_pb_CheckOutputs', prepare_outputs)
    monkeypatch.setattr(window, '_set_single_filelist_text', lambda **_kwargs: None)
    monkeypatch.setattr(bids_creator, '_proc_meg_bids', lambda **_kwargs: None)

    try:
        with caplog.at_level(logging.INFO, logger=bids_creator.logger.name):
            window._action_pb_run()

        message = 'BIDS conversion finished successfully.'
        assert window.ui.statusbar.currentMessage() == message
        assert window.ui.pb_review_errors.isHidden()
        assert capsys.readouterr().out.rstrip().splitlines()[-1] == message
        completion_records = [
            record for record in caplog.records
            if record.getMessage() == message
        ]
        assert len(completion_records) == 1
        assert completion_records[0].levelno == logging.INFO
        assert completed == [True]
    finally:
        window.close()


@pytest.mark.parametrize('failed_stage', ['meg', 'mri'])
def test_run_reports_caught_conversion_errors(
        tmp_path, monkeypatch, qapp, caplog, capsys, failed_stage):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    run_dict = _run_dict()
    if failed_stage == 'meg':
        run_dict.update(mri_none=True, mri_bsight=False, mri_elec=False)
    else:
        run_dict.update(meg_dataset_list=[])
    window = bids_creator.BIDS_MainWindow(run_dict=run_dict)
    completed = []
    window.conversion_finished.connect(lambda: completed.append(True))

    def prepare_outputs():
        if failed_stage == 'meg':
            window.io_mapping = {
                '/tmp/input.ds': {'bidspath': '/tmp/bids/output_meg.ds'}
            }
        else:
            window.io_mapping = {}
            window.anat_io_mapping = {
                '/tmp/mri.nii.gz': {'bidspath': '/tmp/bids/output_T1w.nii.gz'}
            }
            window._anat_idx = 0
        return True

    def fail_conversion(**_kwargs):
        raise RuntimeError(f'{failed_stage} failed')

    monkeypatch.setattr(window, '_action_pb_CheckOutputs', prepare_outputs)
    monkeypatch.setattr(window, '_set_single_filelist_text', lambda **_kwargs: None)
    monkeypatch.setattr(bids_creator, '_proc_meg_bids', (
        fail_conversion if failed_stage == 'meg' else lambda **_kwargs: None
    ))
    monkeypatch.setattr(bids_creator, '_proc_mri_bids', (
        fail_conversion if failed_stage == 'mri' else lambda **_kwargs: None
    ))

    try:
        with caplog.at_level(logging.INFO, logger=bids_creator.logger.name):
            window._action_pb_run()

        message = 'BIDS conversion finished with errors.'
        assert window.ui.statusbar.currentMessage() == message
        assert capsys.readouterr().out.rstrip().splitlines()[-1] == message
        completion_records = [
            record for record in caplog.records
            if record.getMessage() == message
        ]
        assert len(completion_records) == 1
        assert completion_records[0].levelno == logging.WARNING
        assert completed == [True]
    finally:
        window.close()


def test_error_log_filter_includes_tracebacks_but_not_warnings(
        tmp_path, monkeypatch):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    log_text = (
        '2026-09-25 10:00:00,000 - INFO - test - starting\n'
        '2026-09-25 10:00:01,000 - WARNING - test - warning\n'
        '2026-09-25 10:00:02,000 - ERROR - test - failed\n'
        'Traceback (most recent call last):\n'
        '  File "conversion.py", line 1, in run\n'
        'RuntimeError: failed\n'
        '2026-09-25 10:00:03,000 - CRITICAL - test - stopped\n'
        'critical detail\n'
        '2026-09-25 10:00:04,000 - INFO - test - done\n'
    )

    errors = bids_creator._extract_error_log_blocks(log_text)

    assert 'WARNING' not in errors
    assert 'starting' not in errors
    assert 'done' not in errors
    assert 'ERROR - test - failed' in errors
    assert 'RuntimeError: failed' in errors
    assert 'CRITICAL - test - stopped' in errors
    assert 'critical detail' in errors


def test_log_path_is_propagated_to_bids_creator(
        tmp_path, monkeypatch, qapp):
    _load_bids_creator(tmp_path, monkeypatch)
    log_path = tmp_path / 'bids_conversion.log'
    bids_root = tmp_path / 'bids'
    parent = dataset_gui.GUI_MainWindow(
        log_path=log_path,
        bids_root=bids_root,
    )
    completed = []
    parent.bids_import_finished.connect(lambda: completed.append(True))

    try:
        parent._bids_window_open()

        assert parent.bids_gui.log_path == log_path.resolve()
        assert parent.bids_gui.opts['bids_dir'] == str(bids_root.resolve())
        assert parent.bids_gui.ui.te_bids_dir.toPlainText() == str(
            bids_root.resolve()
        )
        parent.bids_gui.conversion_finished.emit()
        assert completed == [True]
    finally:
        if hasattr(parent, 'bids_gui'):
            parent.bids_gui.close()
        parent.close()


def test_procfile_helpers_filter_qa_and_sort_versions(tmp_path):
    for filename in (
        'hariri_v2.py',
        'hariri_v10.py',
        'hariri_custom.sh',
        'hariri_v20.qa',
        'other_v30.py',
    ):
        (tmp_path / filename).touch()

    assert dataset_gui._task_procfiles(tmp_path, 'HaRiRi') == [
        'hariri_v10.py',
        'hariri_v2.py',
        'hariri_custom.sh',
    ]


def test_read_noqa_tasks_normalizes_case_and_whitespace(tmp_path):
    (tmp_path / 'noqa.qa').write_text(
        ' EmptyRoom \n\nrestEC\nRESTeo\n movie \n',
        encoding='utf-8',
    )

    assert dataset_gui._read_noqa_tasks(tmp_path) == frozenset({
        'emptyroom', 'restec', 'resteo', 'movie',
    })
    assert dataset_gui._read_noqa_tasks(tmp_path / 'missing') == frozenset()


def test_read_noqa_tasks_logs_and_falls_back_when_unreadable(
        tmp_path, monkeypatch, caplog):
    (tmp_path / 'noqa.qa').touch()
    original_read_text = Path.read_text

    def fail_noqa_read(path, *args, **kwargs):
        if path.name == 'noqa.qa':
            raise OSError('read failed')
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', fail_noqa_read)

    with caplog.at_level(logging.WARNING):
        assert dataset_gui._read_noqa_tasks(tmp_path) == frozenset()
    assert 'Could not read QA exemption file' in caplog.text


def test_qa_review_text_is_aligned_and_failures_first():
    result = {
        'task': 'hariri',
        'qa_file': '/qa/hariri_v2.qa',
        'overall': 'fail',
        'summary': {'pass': 1, 'fail': 1, 'skipped': 1},
        'checks': [
            {
                'term': 'LResponse', 'operator': '==', 'expected': 50,
                'actual': 50, 'status': 'pass', 'optional': False,
            },
            {
                'term': 'RResponse', 'operator': '>', 'expected': 50,
                'actual': 40, 'status': 'fail', 'optional': False,
            },
            {
                'term': 'Optional', 'operator': '<', 'expected': 2,
                'actual': None, 'status': 'skipped', 'optional': True,
            },
        ],
    }

    text = dataset_gui._qa_review_text(result)

    assert text.splitlines()[0] == 'HARIRI  <FAIL>'
    assert 'QA file: hariri_v2.qa' in text
    assert text.index('RResponse') < text.index('LResponse')
    assert '> 50' in text
    assert '<FAIL>' in text
    assert '—' in text
    assert '<SKIPPED>' in text


def test_event_counts_include_all_events_in_deterministic_order():
    raw = SimpleNamespace(annotations=[
        {'description': 'probe_face'},
        {'description': 'response_hit'},
        {'description': 'probe_face'},
        {'description': 'Encode'},
        {'description': 'encode'},
    ])

    assert dataset_gui._event_counts(raw) == (
        ('probe_face', 2),
        ('Encode', 1),
        ('encode', 1),
        ('response_hit', 1),
    )


def test_batch_review_text_has_one_metadata_block_per_dataset():
    qa_result = {
        'task': 'hariri',
        'qa_file': '/qa/hariri_v2.qa',
        'overall': 'fail',
        'summary': {'pass': 1, 'fail': 1, 'skipped': 0},
        'checks': [
            {
                'term': 'response_hit', 'operator': '>', 'expected': 120,
                'actual': 100, 'status': 'fail', 'optional': False,
            },
            {
                'term': 'probe_face', 'operator': '==', 'expected': 90,
                'actual': 90, 'status': 'pass', 'optional': False,
            },
        ],
    }
    blocks = (
        {
            'task': 'hariri', 'run': '001', 'dataset': 'first.ds',
            'movement': '0.25 cm', 'duration': '300 s', 'kind': 'qa',
            'qa_result': qa_result,
        },
        {
            'task': 'hariri', 'run': '002', 'dataset': 'second.ds',
            'movement': 'No hz2.ds', 'duration': '298 s',
            'kind': 'events',
            'note': 'No compatible QA file; event counts shown.',
            'event_counts': (('probe_face', 90), ('response_hit', 80)),
        },
        {
            'task': 'rest', 'run': '001', 'dataset': 'rest.ds',
            'movement': 'unavailable', 'duration': 'unavailable',
            'kind': 'error', 'error': 'Trigger processing failed',
        },
    )

    text = dataset_gui._batch_review_text(blocks)

    assert text.count('HARIRI — Run') == 2
    assert 'HARIRI — Run 001  <FAIL>' in text
    assert 'Movement max: 0.25 cm  |  Duration: 300 s' in text
    assert text.index('response_hit', text.index('QA file:')) < text.index(
        'probe_face', text.index('QA file:')
    )
    assert 'HARIRI — Run 002  <EVENT COUNTS>' in text
    assert 'Event         Count' in text
    assert 'probe_face    90' in text
    assert 'response_hit' in text
    assert 'REST — Run 001  <ERROR>' in text
    assert 'Error: Trigger processing failed' in text


def test_dataset_tile_selects_qa_for_proc_version_and_places_buttons(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        (
            'hariri_v2.py',
            'hariri_v10.py',
            'hariri.qa',
            'hariri_v2.qa',
            'hariri_v3.qa',
            'hariri_v11.qa',
        ),
    )

    try:
        proc_files = [
            tile.ui.ProcFileComboBox.itemText(index)
            for index in range(tile.ui.ProcFileComboBox.count())
        ]
        assert proc_files == ['hariri_v10.py', 'hariri_v2.py']
        assert tile._qa_file.endswith('hariri_v3.qa')
        assert tile.ui.pb_QAEvts.isEnabled()
        layout = tile.ui.horizontalLayout_2
        assert layout.indexOf(tile.ui.pb_TrigProcess) + 1 == layout.indexOf(
            tile.ui.pb_QAEvts
        )
        assert layout.indexOf(tile.ui.pb_QAEvts) + 1 == layout.indexOf(
            tile.ui.pb_ReviewQAFails
        )
        assert layout.indexOf(tile.ui.pb_ReviewQAFails) + 1 == layout.indexOf(
            tile.ui.pb_PlotTrig
        )

        tile.ui.ProcFileComboBox.setCurrentText('hariri_v2.py')

        assert tile._qa_file.endswith('hariri_v2.qa')
        assert tile._qa_result is None
        assert tile.ui.pb_ReviewQAFails.isHidden()
    finally:
        tile.close()


def test_dataset_tile_status_bar_is_leftmost_and_defaults_yellow(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'hariri_v2.qa'),
    )

    try:
        assert tile.ui.verticalLayout_2.indexOf(tile.ui.statusBar) == 0
        assert tile.ui.verticalLayout_2.indexOf(tile.ui.frame) == 1
        assert tile.ui.statusBar.minimumWidth() == 10
        assert tile.ui.statusBar.maximumWidth() == 10
        assert dataset_gui._TILE_STATUS_COLORS['yellow'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert 'MarkerFile.mrk is missing' in tile.ui.statusBar.toolTip()

        tile.head_movement = 0.5
        tile._refresh_status_bar()
        assert dataset_gui._TILE_STATUS_COLORS['red'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert '0.5 cm or greater' in tile.ui.statusBar.toolTip()
    finally:
        tile.close()


def test_dataset_tile_status_bar_is_yellow_without_trigger_file(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.qa',),
    )

    try:
        assert dataset_gui._TILE_STATUS_COLORS['yellow'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert 'no trigger-processing file' in tile.ui.statusBar.toolTip()
    finally:
        tile.close()


def test_noqa_task_is_neutral_but_keeps_manual_files_available(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'hariri_v2.qa'),
        noqa_tasks=('HaRiRi',),
    )

    try:
        assert tile._ignore_encode_qa
        assert tile.ui.ProcFileComboBox.currentText() == 'hariri_v2.py'
        assert tile._qa_file.endswith('hariri_v2.qa')
        assert tile.ui.pb_QAEvts.isEnabled()
        assert dataset_gui._NO_QA_STATUS in tile.ui.lbl_Status.text()
        assert dataset_gui._TILE_STATUS_COLORS['neutral'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert tile.ui.statusBar.toolTip() == (
            f'Neutral: {dataset_gui._NO_QA_STATUS}'
        )

        tile._trigproc_error = True
        tile._qa_status = 'QA ERROR hariri_v2.qa'
        tile.head_movement = 'Mvt - Hz Read Error'
        tile.set_status_label()
        assert dataset_gui._TILE_STATUS_COLORS['neutral'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert dataset_gui._red_barred_html(
            'Trigproc Error (check terminal)'
        ) in tile.ui.lbl_Status.text()

        tile.head_movement = 0.5
        tile.set_status_label()
        assert dataset_gui._TILE_STATUS_COLORS['red'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert 'movement is 0.5 cm or greater' in (
            tile.ui.statusBar.toolTip()
        )
    finally:
        tile.close()


def test_dataset_tile_status_bar_uses_aggregate_processing_state(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'hariri_v2.qa'),
    )
    dataset_path = tmp_path / 'SUBJ_hariri_20260101_001.ds'
    dataset_path.mkdir()
    (dataset_path / 'MarkerFile.mrk').touch()
    tile.fname = str(dataset_path)

    try:
        tile._qa_result = {'overall': 'pass'}
        tile.head_movement = 0.49
        tile._refresh_status_bar()
        assert dataset_gui._TILE_STATUS_COLORS['green'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert tile.ui.statusBar.toolTip().startswith('Green:')

        tile.head_movement = 0.5
        tile.set_status_label()
        assert dataset_gui._TILE_STATUS_COLORS['red'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert '0.5 cm or greater' in tile.ui.statusBar.toolTip()
        assert dataset_gui._red_barred_html('MVT=0.50cm') in (
            tile.ui.lbl_Status.text()
        )

        tile._qa_result = {'overall': 'fail'}
        tile._refresh_status_bar()
        assert dataset_gui._TILE_STATUS_COLORS['red'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert 'event QA failed' in tile.ui.statusBar.toolTip()

        tile._qa_result = None
        tile._qa_status = 'QA ERROR hariri_v2.qa'
        tile._refresh_status_bar()
        assert dataset_gui._TILE_STATUS_COLORS['red'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert 'could not be completed' in tile.ui.statusBar.toolTip()

        tile._qa_status = ''
        tile._trigproc_error = True
        tile.set_status_label()
        assert dataset_gui._TILE_STATUS_COLORS['red'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert 'trigger processing failed' in tile.ui.statusBar.toolTip()
        assert dataset_gui._red_barred_html(
            'Trigproc Error (check terminal)'
        ) in tile.ui.lbl_Status.text()
    finally:
        tile.close()


def test_error_dataset_tile_has_leftmost_red_status_bar(qapp):
    tile = dataset_gui.ErrorDatasetTile(
        fname='/data/broken.ds',
        error_type='Read error',
        error_code='could not read dataset',
    )

    try:
        assert tile.ui.verticalLayout_2.indexOf(tile.ui.statusBar) == 0
        assert tile.ui.verticalLayout_2.indexOf(tile.ui.frame) == 1
        assert dataset_gui._TILE_STATUS_COLORS['red'] in (
            tile.ui.statusBar.styleSheet()
        )
        assert 'could not be initialized' in tile.ui.statusBar.toolTip()
    finally:
        tile.close()


def test_red_barred_button_text_preserves_button_clicks(qapp):
    button = dataset_gui.QtWidgets.QPushButton('Review QAFails')
    clicks = []
    button.clicked.connect(lambda: clicks.append(True))

    label = dataset_gui._set_red_barred_button_text(
        button,
        'Review QAFails',
    )
    button.click()

    assert clicks == [True]
    assert button.text() == ''
    assert button.accessibleName() == 'Review QAFails'
    assert label.text() == dataset_gui._red_barred_html(
        'Review QAFails'
    )


def test_dataset_tile_qa_status_and_review_popup(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'hariri_v2.qa'),
    )
    result = {
        'task': 'hariri',
        'qa_file': str(tmp_path / 'megcore/trigproc/hariri_v2.qa'),
        'overall': 'fail',
        'summary': {'pass': 1, 'fail': 1, 'skipped': 0},
        'checks': [
            {
                'term': 'response_hit', 'operator': '>', 'expected': 120,
                'actual': 100, 'status': 'fail', 'optional': False,
            },
            {
                'term': 'probe_face', 'operator': '==', 'expected': 90,
                'actual': 90, 'status': 'pass', 'optional': False,
            },
        ],
    }
    monkeypatch.setattr(dataset_gui, 'run_qa_file', lambda *_a, **_k: result)

    try:
        assert tile.qa_events() == result
        assert (
            'QA hariri_v2.qa: '
            + dataset_gui._red_barred_html('FAIL (P=1 F=1 S=0)')
        ) in (
            tile.ui.lbl_Status.text()
        )
        assert not tile.ui.pb_ReviewQAFails.isHidden()
        assert tile._review_qa_fails_label.text() == (
            dataset_gui._red_barred_html('Review QAFails')
        )

        dialogs = []

        def capture_dialog(dialog):
            dialogs.append(dialog)
            return dataset_gui.QtWidgets.QDialog.DialogCode.Rejected

        monkeypatch.setattr(
            dataset_gui.QtWidgets.QDialog,
            'exec',
            capture_dialog,
        )
        tile.show_qa_failures()

        assert len(dialogs) == 1
        text_widget = dialogs[0].findChild(
            dataset_gui.QtWidgets.QPlainTextEdit,
            'qa_failure_review_text',
        )
        assert text_widget.isReadOnly()
        assert text_widget.toPlainText() == dataset_gui._qa_review_text(result)
    finally:
        tile.close()


def test_dataset_tile_hides_review_after_passing_rerun(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'hariri_v2.qa'),
    )
    result = {
        'task': 'hariri',
        'qa_file': str(tmp_path / 'megcore/trigproc/hariri_v2.qa'),
        'overall': 'pass',
        'summary': {'pass': 1, 'fail': 0, 'skipped': 0},
        'checks': [{
            'term': 'probe_face', 'operator': '==', 'expected': 90,
            'actual': 90, 'status': 'pass', 'optional': False,
        }],
    }
    monkeypatch.setattr(dataset_gui, 'run_qa_file', lambda *_a, **_k: result)

    try:
        tile.ui.pb_ReviewQAFails.show()
        tile.qa_events()

        assert tile.ui.pb_ReviewQAFails.isHidden()
        assert 'QA hariri_v2.qa: PASS (P=1 F=0 S=0)' in (
            tile.ui.lbl_Status.text()
        )
    finally:
        tile.close()


def test_dataset_tile_reports_qa_errors_without_review_button(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'hariri_v2.qa'),
    )

    def fail_qa(*_args, **_kwargs):
        raise ValueError('invalid QA definition')

    monkeypatch.setattr(dataset_gui, 'run_qa_file', fail_qa)

    try:
        tile.ui.pb_ReviewQAFails.show()

        assert tile.qa_events(show_error_dialog=False) is None
        assert dataset_gui._red_barred_html(
            'QA ERROR hariri_v2.qa'
        ) in tile.ui.lbl_Status.text()
        assert tile.ui.pb_ReviewQAFails.isHidden()
    finally:
        tile.close()


def test_dataset_tile_disables_qa_without_compatible_file(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'other_v2.qa'),
    )

    try:
        assert tile._qa_file is None
        assert not tile.ui.pb_QAEvts.isEnabled()
        assert 'No QA File' in tile.ui.lbl_Status.text()
        assert dataset_gui._TILE_STATUS_COLORS['yellow'] in (
            tile.ui.statusBar.styleSheet()
        )
    finally:
        tile.close()


def test_encode_and_qa_all_runs_in_background_and_continues_errors(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'hariri_v2.qa'),
    )
    parent = dataset_gui.GUI_MainWindow()
    parent._add_tile(tile)
    parent._add_tile(dataset_gui.ErrorDatasetTile(
        fname='/data/broken.ds',
        error_type=RuntimeError,
        error_code='could not read dataset',
    ))
    release_worker = threading.Event()
    worker_threads = []
    main_thread = threading.get_ident()
    qa_result = {
        'task': 'hariri',
        'qa_file': '/qa/hariri_v2.qa',
        'overall': 'pass',
        'summary': {'pass': 1, 'fail': 0, 'skipped': 0},
        'checks': [],
    }

    def run_job(job):
        worker_threads.append(threading.get_ident())
        release_worker.wait(3)
        if job.initialization_error is not None:
            return dataset_gui._BatchOutcome(error=job.initialization_error)
        return dataset_gui._BatchOutcome(
            raw=SimpleNamespace(annotations=[]),
            processed=True,
            qa_result=qa_result,
        )

    monkeypatch.setattr(dataset_gui, '_run_batch_job', run_job)

    try:
        parent.ui.pb_CheckData.click()

        assert parent._busy
        assert parent.windowTitle() == 'MEG Dataset GUI (0% complete)'
        assert not parent.ui.centralwidget.isEnabled()
        assert parent.ui.pb_CheckData.text() == 'Encode+QA All'
        release_worker.set()
        _wait_for(qapp, lambda: not parent._busy)

        assert worker_threads
        assert all(thread != main_thread for thread in worker_threads)
        assert parent.windowTitle() == 'MEG Dataset GUI'
        assert parent.ui.centralwidget.isEnabled()
        assert not parent.ui.pb_ReviewResults.isHidden()
        assert [block['kind'] for block in parent._last_batch_results] == [
            'qa', 'error'
        ]
        assert parent._last_batch_results[1]['error'] == (
            'could not read dataset'
        )
    finally:
        release_worker.set()
        parent._thread_pool.waitForDone()
        parent.close()


def test_encode_and_qa_all_skips_noqa_tasks(
        tmp_path, monkeypatch, qapp):
    tile = _make_dataset_tile(
        tmp_path,
        monkeypatch,
        qapp,
        ('hariri_v2.py', 'hariri_v2.qa'),
        noqa_tasks=('HARIRI',),
    )
    tile.raw = SimpleNamespace(times=[0, 10], annotations=[])
    parent = dataset_gui.GUI_MainWindow()
    parent._add_tile(tile)
    calls = []
    monkeypatch.setattr(
        dataset_gui,
        '_run_trigger_processing',
        lambda *_args, **_kwargs: calls.append('trigger'),
    )
    monkeypatch.setattr(
        dataset_gui,
        'run_qa_file',
        lambda *_args, **_kwargs: calls.append('qa'),
    )

    try:
        parent.ui.pb_CheckData.click()
        _wait_for(qapp, lambda: not parent._busy)

        assert calls == []
        assert len(parent._last_batch_results) == 1
        result = parent._last_batch_results[0]
        assert result['kind'] == 'events'
        assert result['note'] == dataset_gui._NO_QA_STATUS
        assert dataset_gui._TILE_STATUS_COLORS['neutral'] in (
            tile.ui.statusBar.styleSheet()
        )
    finally:
        parent._thread_pool.waitForDone()
        parent.close()


def test_encode_and_qa_all_accepts_empty_tile_list(qapp):
    parent = dataset_gui.GUI_MainWindow()

    try:
        assert parent.ui.pb_ReviewResults.isHidden()
        parent.ui.pb_CheckData.click()
        assert parent.ui.scrollAreaWidgetContents.count() == 0
        assert parent.ui.pb_ReviewResults.isHidden()
    finally:
        parent.close()


def test_main_window_title_reports_integer_percent_complete(qapp):
    parent = dataset_gui.GUI_MainWindow()

    try:
        assert parent.windowTitle() == 'MEG Dataset GUI'
        parent._begin_operation(10)
        parent._advance_progress()
        parent._advance_progress()
        parent._advance_progress()
        assert parent.windowTitle() == 'MEG Dataset GUI (30% complete)'
        parent._restore_idle_state()
        assert parent.windowTitle() == 'MEG Dataset GUI'
    finally:
        parent.close()


def test_dropped_datasets_load_in_background_with_title_progress(
        tmp_path, monkeypatch, qapp):
    config_path = tmp_path / 'defaults.yml'
    _write_defaults(config_path, '/config/bids')
    monkeypatch.setenv('HOME', str(tmp_path))
    config = dataset_gui._initialize_config(config_path)
    trig_dir = tmp_path / 'megcore' / 'trigproc'
    trig_dir.mkdir(parents=True, exist_ok=True)
    config.TRIG_FILE_LOC = str(trig_dir)

    second_dataset = threading.Event()
    worker_threads = []
    main_thread = threading.get_ident()

    def prepare(fname):
        worker_threads.append(threading.get_ident())
        if fname.endswith('broken.ds'):
            second_dataset.wait(3)
            raise RuntimeError('broken dataset')
        return dataset_gui._PreparedDataset(
            fname=fname,
            raw=SimpleNamespace(times=[0, 10], annotations=[]),
            head_movement=0.1,
            early_termination=False,
        )

    monkeypatch.setattr(dataset_gui, '_prepare_dataset', prepare)
    parent = dataset_gui.GUI_MainWindow()
    parent.meg_files = [
        '/data/SUBJ_hariri_20260101_001.ds',
        '/data/broken.ds',
    ]

    try:
        parent.populate_file_tiles()
        assert parent.windowTitle() == 'MEG Dataset GUI (0% complete)'
        assert not parent.ui.centralwidget.isEnabled()

        _wait_for(
            qapp,
            lambda: parent.windowTitle() == 'MEG Dataset GUI (50% complete)',
        )
        assert parent.ui.scrollAreaWidgetContents.count() == 1
        second_dataset.set()
        _wait_for(qapp, lambda: not parent._busy)

        assert all(thread != main_thread for thread in worker_threads)
        assert parent.windowTitle() == 'MEG Dataset GUI'
        assert parent.ui.centralwidget.isEnabled()
        assert parent.ui.FileDrop.acceptDrops()
        assert parent.ui.scrollAreaWidgetContents.count() == 2
        second_item = parent.ui.scrollAreaWidgetContents.item(1)
        assert isinstance(
            parent.ui.scrollAreaWidgetContents.itemWidget(second_item),
            dataset_gui.ErrorDatasetTile,
        )
    finally:
        second_dataset.set()
        parent._thread_pool.waitForDone()
        parent.close()


def test_batch_review_popup_is_read_only_snapshot(monkeypatch, qapp):
    parent = dataset_gui.GUI_MainWindow()
    tile = dataset_gui.QtWidgets.QWidget()
    tile.fname = '/data/SUBJ_hariri_20260101_001.ds'
    tile.taskname = 'hariri'
    tile.run = '001'
    tile.head_movement = 0.123
    tile.duration_seconds = 301
    tile.raw = SimpleNamespace(annotations=[
        {'description': 'probe_face'},
        {'description': 'probe_face'},
        {'description': 'response_hit'},
    ])
    tile._qa_result = None
    tile._qa_status = 'No QA File'
    item = dataset_gui.QtWidgets.QListWidgetItem()
    parent.ui.scrollAreaWidgetContents.addItem(item)
    parent.ui.scrollAreaWidgetContents.setItemWidget(item, tile)
    dialogs = []

    def capture_dialog(dialog):
        dialogs.append(dialog)
        return dataset_gui.QtWidgets.QDialog.DialogCode.Rejected

    monkeypatch.setattr(dataset_gui.QtWidgets.QDialog, 'exec', capture_dialog)

    try:
        parent._last_batch_results = (
            parent._batch_result_for_tile(tile),
        )
        parent.ui.pb_ReviewResults.show()
        tile.raw.annotations.append({'description': 'late_change'})
        tile.head_movement = 9.9
        parent.show_batch_results()

        assert len(dialogs) == 1
        text_widget = dialogs[0].findChild(
            dataset_gui.QtWidgets.QPlainTextEdit,
            'batch_qa_review_text',
        )
        assert text_widget.isReadOnly()
        text = text_widget.toPlainText()
        assert 'HARIRI — Run 001  <EVENT COUNTS>' in text
        assert 'Movement max: 0.12 cm  |  Duration: 301 s' in text
        assert 'probe_face    2' in text
        assert 'response_hit  1' in text
        assert 'late_change' not in text
        assert '9.90 cm' not in text

        parent.clear_all_entries()
        assert parent._last_batch_results == ()
        assert parent.ui.pb_ReviewResults.isHidden()
    finally:
        parent.close()


def test_review_errors_uses_only_latest_failed_run_log_range(
        tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    log_path = tmp_path / 'bids_conversion.log'
    dataset_gui._initialize_file_logging(log_path)
    run_dict = _run_dict()
    run_dict.update(mri_none=True, mri_bsight=False, mri_elec=False)
    window = bids_creator.BIDS_MainWindow(
        run_dict=run_dict,
        log_path=log_path,
    )

    def prepare_outputs():
        window.io_mapping = {
            '/tmp/input.ds': {'bidspath': '/tmp/bids/output_meg.ds'}
        }
        return True

    def fail_conversion(**_kwargs):
        logging.getLogger('conversion.library').warning('CURRENT WARNING')
        raise RuntimeError('CURRENT FAILURE')

    monkeypatch.setattr(window, '_action_pb_CheckOutputs', prepare_outputs)
    monkeypatch.setattr(window, '_set_single_filelist_text', lambda **_kwargs: None)
    monkeypatch.setattr(bids_creator, '_proc_meg_bids', fail_conversion)
    logging.getLogger('conversion.library').error('OLDER FAILURE')

    try:
        assert window.ui.pb_review_errors.isHidden()
        window._action_pb_run()
        logging.getLogger('conversion.library').error('LATER FAILURE')
        for handler in logging.getLogger().handlers:
            handler.flush()

        review_text = window._error_review_text()
        assert not window.ui.pb_review_errors.isHidden()
        assert review_text.splitlines()[0] == (
            f'The full log is located {log_path.resolve()}'
        )
        assert 'MEG conversion failed for /tmp/input.ds' in review_text
        assert 'RuntimeError: CURRENT FAILURE' in review_text
        assert 'CURRENT WARNING' not in review_text
        assert 'OLDER FAILURE' not in review_text
        assert 'LATER FAILURE' not in review_text

        dialogs = []

        def capture_dialog(dialog):
            dialogs.append(dialog)
            return bids_creator.QtWidgets.QDialog.DialogCode.Rejected

        monkeypatch.setattr(
            bids_creator.QtWidgets.QDialog,
            'exec',
            capture_dialog,
        )
        window._show_run_errors()

        assert len(dialogs) == 1
        assert dialogs[0].windowTitle() == 'BIDS Conversion Errors'
        text_widget = dialogs[0].findChild(
            bids_creator.QtWidgets.QPlainTextEdit,
            'bids_conversion_error_text',
        )
        assert text_widget.isReadOnly()
        assert text_widget.toPlainText() == review_text

        def successful_conversion(**_kwargs):
            assert window.ui.pb_review_errors.isHidden()

        monkeypatch.setattr(
            bids_creator, '_proc_meg_bids', successful_conversion
        )
        window._action_pb_run()

        assert window.ui.pb_review_errors.isHidden()
        assert window._last_run_log_range is None
    finally:
        window.close()
        _remove_log_handler(log_path)


def test_library_error_exposes_review_button_without_raised_exception(
        tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    log_path = tmp_path / 'bids_conversion.log'
    dataset_gui._initialize_file_logging(log_path)
    run_dict = _run_dict()
    run_dict.update(mri_none=True, mri_bsight=False, mri_elec=False)
    window = bids_creator.BIDS_MainWindow(
        run_dict=run_dict,
        log_path=log_path,
    )

    def prepare_outputs():
        window.io_mapping = {
            '/tmp/input.ds': {'bidspath': '/tmp/bids/output_meg.ds'}
        }
        return True

    def log_error(**_kwargs):
        logging.getLogger('conversion.library').error('LIBRARY ERROR')

    monkeypatch.setattr(window, '_action_pb_CheckOutputs', prepare_outputs)
    monkeypatch.setattr(window, '_set_single_filelist_text', lambda **_kwargs: None)
    monkeypatch.setattr(bids_creator, '_proc_meg_bids', log_error)

    try:
        window._action_pb_run()

        assert not window.ui.pb_review_errors.isHidden()
        assert window.ui.statusbar.currentMessage() == (
            'BIDS conversion finished with errors.'
        )
        assert 'LIBRARY ERROR' in window._error_review_text()
    finally:
        window.close()
        _remove_log_handler(log_path)


def test_error_review_reports_missing_logfile(tmp_path, monkeypatch, qapp):
    bids_creator = _load_bids_creator(tmp_path, monkeypatch)
    log_path = tmp_path / 'missing.log'
    window = bids_creator.BIDS_MainWindow(log_path=log_path)
    window._last_run_log_range = (0, 10)

    try:
        review_text = window._error_review_text()

        assert review_text.startswith(
            f'The full log is located {log_path.resolve()}\n\n'
        )
        assert 'Unable to read the RUN errors:' in review_text
    finally:
        window.close()


def test_restore_bids_creator_checks_without_running_conversion():
    calls = []

    class FakeBidsWindow:
        def check_restored_outputs(self):
            calls.append('check')

    class FakeParent:
        def _bids_window_open(self, meg_dsets=None, run_dict=None):
            calls.append(('open', meg_dsets, run_dict))
            self.bids_gui = FakeBidsWindow()

    parent = FakeParent()

    dataset_gui.GUI_MainWindow.restore_bids_creator(parent, _run_dict())

    assert calls == [('open', None, _run_dict()), 'check']
