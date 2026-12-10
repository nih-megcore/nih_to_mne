#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: jstout

TODO: 
    1)Button to launch full logfile read

####### BASIC Class explanation ###########
qa_mri_class - mri finder and json QA and freesurfer qa
meg_class - minimal wrapper
meg_list_class - List of meg_class
_subject_bids_info  - MIXIN of qa_mri_class/meg_class/meg_list_class
subject_bids_info  - Factory method to load saved or generate from new
subject_tile                         
"""
import os,os.path as op
import fcntl
import glob
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
import mne
import numpy as np
import dill
import yaml
from scipy.stats import zscore, trim_mean
import pandas as pd
import pyctf
import mne_bids
from nih2mne.megcore_prep_mri_bids import mripreproc
from collections import OrderedDict
from datetime import datetime

CFG_VERSION = 1.0

_YAML_SAFE_LOADER = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)

_YAML_TRANSIENT_ATTRIBUTES = {
    'current_meg_dset',
    'meg_emptyroom',
    'psd',
    'raw',
    '_orig_bads',
}

_MANUAL_BAD_FIELDS = ('channels', 'segments')


def _is_bad_segment(description):
    return (isinstance(description, str)
            and description[:4].lower() == 'bad_'
            and bool(description[4:].strip()))


def _read_megqa_yaml(fname):
    with open(fname, encoding='utf-8') as stream:
        return yaml.load(stream, Loader=_YAML_SAFE_LOADER)


def _megqa_entries(data, bids_root):
    """Index YAML records by dataset path, including in moved projects."""
    stored_root = op.expanduser(data.get('bids_root') or bids_root)
    return {
        _subject_bids_info._replace_bids_root(
            op.abspath(op.join(stored_root, entry['rel_path'])),
            stored_root, bids_root): entry
        for entry in data.get('meg_list', [])
    }


@contextmanager
def _lock_megqa_yaml(fname):
    """Serialize read-modify-write transactions across subject panels."""
    # Use the same lock for a shared YAML and any symlink pointing to it.
    fname = Path(fname).resolve()
    fname.parent.mkdir(parents=True, exist_ok=True)
    # Keep a stable lock inode while the YAML itself is atomically replaced.
    with fname.with_name(f'.{fname.name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield fname


def _copy_manual_bads(destination, source):
    for key in _MANUAL_BAD_FIELDS:
        if key in source:
            destination[key] = source[key]
        else:
            destination.pop(key, None)


def _write_megqa_yaml(fname, data):
    """Replace the YAML only after the entire document has been written."""
    with tempfile.TemporaryDirectory(dir=fname.parent) as temp_dir:
        temp_path = Path(temp_dir) / fname.name
        with temp_path.open('w', encoding='utf-8') as stream:
            yaml.safe_dump(data, stream, sort_keys=False, default_flow_style=False)
        if fname.exists():
            temp_path.chmod(fname.stat().st_mode & 0o777)
        temp_path.replace(fname)


def _resolve_linked_bids_path(path):
    """Resolve parent directory links while preserving the BIDS basename."""
    path = op.abspath(os.fspath(path))
    return op.join(op.realpath(op.dirname(path)), op.basename(path))


def _as_yaml_data(value, attribute='value'):
    """Convert supported megQA state to data accepted by safe YAML."""
    if isinstance(value, np.ndarray):
        return _as_yaml_data(value.tolist(), attribute)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            _as_yaml_data(key, attribute): _as_yaml_data(item, attribute)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_as_yaml_data(item, attribute) for item in value]
    raise TypeError(
        f'Attribute {attribute!r} contains unsupported YAML value '
        f'{type(value).__name__}')


def _object_yaml_attributes(instance):
    """Return editable attributes while omitting runtime-only objects."""
    return {
        key: _as_yaml_data(value, key)
        for key, value in instance.__dict__.items()
        if key not in _YAML_TRANSIENT_ATTRIBUTES and key != 'meg_list'
    }


def _apply_yaml_attributes(instance, data, skip=()):
    """Apply editable fields without allowing Python internals to be replaced."""
    for key, value in data.items():
        if key in skip:
            continue
        if not isinstance(key, str):
            raise ValueError('megQA YAML attribute names must be strings')
        if key.startswith('__') and key.endswith('__'):
            raise ValueError(f'megQA YAML cannot set internal attribute {key!r}')
        setattr(instance, key, value)


def _read_last_line(fname, block_size=4096):
    """Read the final line without loading an entire potentially large log."""
    with open(fname, 'rb') as stream:
        stream.seek(0, os.SEEK_END)
        position = stream.tell()
        buffer = b''

        while position > 0:
            read_size = min(block_size, position)
            position -= read_size
            stream.seek(position)
            buffer = stream.read(read_size) + buffer
            stripped = buffer.rstrip(b'\r\n')
            if position == 0 or b'\n' in stripped or b'\r' in stripped:
                lines = stripped.splitlines()
                if len(lines) == 0:
                    return ''
                return lines[-1].decode('utf-8', errors='replace')
        return ''


jump_thresh = 1.5e-07 #Abs value thresh

# Configure for slurm setup
if 'OMP_NUM_THREADS' in os.environ:
    n_jobs = int(os.environ['OMP_NUM_THREADS'])
else: 
    n_jobs = -1


                           
def run_sbatch(cmd=None, mem=None, threads=None, time="02:00:00", 
               sbatch_dep=None, logdir=None, logfile_prefix=None):
    '''
    Wrap an sbatch submission

    Parameters
    ----------
    cmd : str, optional
        Command to be run. The default is None.
    mem : str, optional
        Memory in Gigs. The default is None.
    threads : str, optional
        Number of cpus. The default is None.
    time : str, optional
        Max time allotted for compute. The default is "02:00:00".
    sbatch_dep : TYPE, optional
        DESCRIPTION. The default is None.
    logdir : str, optional
        Output Folder for the error and stdout files
    logfile_prefix : str, optional 
        Prefix for logfile filename

    Returns
    -------
    sbatch1_ID : int
        Use to chain dependencies.

    '''
    script = f'#! /bin/bash\n {cmd}\n'
    if logdir==None and logfile_prefix==None:
        submission = subprocess.run(["sbatch", f"--mem={mem}g", f"--time={time}", f"--cpus-per-task={threads}"],
                                    input=script,
                                    capture_output=True,
                                    text=True,
                                    encoding="utf-8")
    else:
        if logdir==None:
            logdir=op.join(os.getcwd(), 'logdir')
        if not op.exists(logdir):
            os.mkdir(logdir)
        time_postfix = datetime.now().strftime('%Y_%m_%d_%H:%M:%S')
        error_fname = op.join(logdir, f"{logfile_prefix}_{time_postfix}.e")
        stdout_fname = op.join(logdir, f"{logfile_prefix}_{time_postfix}.o")
        
        submission = subprocess.run(["sbatch", f"--mem={mem}g", f"--time={time}",
                                     f"--cpus-per-task={threads}",
                                     f"--error={error_fname}",
                                     f"--output={stdout_fname}"],
                                    input=script,
                                    capture_output=True,
                                    text=True,
                                    encoding="utf-8")
    if submission.returncode == 0:
        print(f"slurm job id: {submission.stdout}")
        sbatch1_ID=submission.stdout
        return sbatch1_ID
    else:
        print(f"sbatch error: {submission.stderr}")


#%%
class qa_megraw_object:
    '''Current minimal template - add more later'''
    def __init__(self, fname, run_qa=False):
        self.rel_path = os.fspath(fname)
        self.fname = op.basename(fname)
        self._get_task()
        self._is_emptyroom()
        self.BADS = {}
        if run_qa==True:
            self.qa_dset()

    def to_dict(self):
        """Return the persistent, text-editable state for this dataset."""
        return _object_yaml_attributes(self)

    @classmethod
    def from_dict(cls, data):
        """Rebuild a MEG dataset record from safe YAML data."""
        if not isinstance(data, dict):
            raise ValueError('Each meg_list entry must be a mapping')
        rel_path = data.get('rel_path')
        if not isinstance(rel_path, str) or not rel_path:
            raise ValueError('Each meg_list entry requires a non-empty rel_path')

        instance = cls(rel_path)
        _apply_yaml_attributes(instance, data)

        if hasattr(instance, 'chan_power'):
            instance.chan_power = np.asarray(instance.chan_power)
        jumps = getattr(instance, 'BADS', {}).get('JUMPS')
        if isinstance(jumps, dict) and 'TSTEP' in jumps:
            jumps['TSTEP'] = np.asarray(jumps['TSTEP'])
        return instance
        
        
    def qa_dset(self):
        'Run the quality assurance on the dataset'
        # Identify and drop channel jumps
        self.BADS['JUMPS'] = self._check_jumps()
        
        # Calculate the 10s epoch trim mean (60% mid) average power
        self._calc_chan_power()
        
        # Compute PSD
        self._compute_psd()
    
    def _get_task(self):
        tmp = self.fname.split('_')
        task_stub = [i for i in tmp if i[0:4]=='task'][0]
        self.task = task_stub.split('-')[-1]
        
    def _is_emptyroom(self):
        eroom_tags = ['empty', 'er','emptyroom', 'noise']
        if self.task.lower() in eroom_tags:
            self.is_emptyroom = True
        else:
            self.is_emptyroom = False
    
    def load(self, load_val=False):
        if self.rel_path.endswith('.fif'):
            raw = mne.io.read_raw_fif(self.rel_path, preload=load_val, verbose=False)
        else:
            raw = mne.io.read_raw_ctf(
                self.rel_path, preload=load_val, system_clock='ignore',
                clean_names=True, verbose=False)
            if raw.compensation_grade != 3:
                raw.apply_gradient_compensation(3)

        self._apply_saved_bads(raw)
        self.raw = raw
        
        # Define useable chans
        self._ref_picks = [i for i in self.raw.ch_names if i[0] in ['B', 'G', 'P','Q','R']]
        chan_picks = [i for i in self.raw.ch_names if i[0]=='M']
        self._chan_picks = [i for i in chan_picks if len(i)==5]  #Some datasets have extra odd chans
        self._megall_picks = self._ref_picks+self._chan_picks
    def _apply_saved_bads(self, raw):
        path = Path(self.rel_path).absolute()
        subject = self.fname.split('_', 1)[0]
        subject_dir = next((p for p in path.parents if p.name == subject), None)
        bads = getattr(self, 'BADS', {})
        if subject_dir is not None:
            bids_root = str(subject_dir.parent)
            yaml_fname, _ = _megqa_filenames(subject, bids_root)
            try:
                data = _read_megqa_yaml(yaml_fname)
            except FileNotFoundError:
                pass
            else:
                entry = _megqa_entries(data, bids_root).get(op.abspath(path))
                if entry is not None:
                    bads = entry.get('BADS', {})

        if 'channels' in bads:
            raw.info['bads'] = [ch for ch in bads['channels'] if ch in raw.ch_names]
        if 'segments' in bads:
            annotations = raw.annotations.copy()
            annotations.delete([
                idx for idx, label in enumerate(annotations.description)
                if _is_bad_segment(label)
            ])
            for segment in bads['segments']:
                if not isinstance(segment, dict) or not _is_bad_segment(segment.get('description')):
                    continue
                annotations.append(
                    segment['onset'] + raw.first_time,
                    segment['duration'], segment['description'],
                    ch_names=[segment.get('ch_names', [])])
            # With no absolute origin, set_annotations expects times relative
            # to the first sample and adds first_time itself.
            if annotations.orig_time is None:
                annotations.onset -= raw.first_time
            raw.set_annotations(annotations, on_missing='ignore')
    
    
    def _check_jumps(self):
        '''
        Jump artifacts with np.diff and abs
        Returns dictionary with jumps segmented into refs and data chans
        '''
        if not hasattr(self, 'raw'):
            self.load(load_val=True)

        ref_picks = [i for i in self.raw.ch_names if i[0] in ['B', 'G', 'P','Q','R']]
        chan_picks = [i for i in self.raw.ch_names if i[0]=='M']
        chan_picks = [i for i in chan_picks if len(i)==5]  #Some datasets have extra odd chans
        megall_picks = ref_picks+chan_picks

        _tmp = self.raw.copy().pick(megall_picks)            
        # _tmp = self.raw.copy().pick(ref_picks)
        dif = mne.io.RawArray(np.diff(_tmp._data), info=_tmp.info)
        
        ch_idx, bad_samps = np.where(np.abs(dif._data) > jump_thresh)
        jump_chans = {dif.ch_names[i]:timeval for i,timeval in zip(set(ch_idx),bad_samps)}
        jump_megs = [i for i in jump_chans if i in chan_picks]
        jump_refs = [i for i in jump_chans if i in ref_picks]
        print(f'Jumps found: {len(jump_chans)}: Refs: {len(jump_refs)}: Grads: {len(jump_megs)}') 
        return {'CHANS': jump_chans, 'TSTEP': bad_samps}
    
    def _calc_chan_power(self):
        if not hasattr(self, 'raw'):
            self.load(load_val=True)
        
        epochs = mne.make_fixed_length_epochs(self.raw, duration=10.0, preload=True)
        epo_pow = epochs._data**2
        epo_pow_av = epo_pow.mean(axis=-1)  #average over time in block
        epo_robust_av = trim_mean(epo_pow_av, proportiontocut=0.2, axis=0)
        self.chan_power = epo_robust_av
        
    def _compute_psd(self):
        # epochs = mne.make_fixed_length_epochs(self.raw, duration=10.0, preload=True)
        self.psd = self.raw.compute_psd()
    
    def _is_valid(self, set_value=None):
        '''Fill in more of this -- maybe '''
        if set_value != None:
            self.is_valid = set_value
        else:
            self.is_valid = True
    
    def button_set_status(self):
        '''Set up toggle for Unchecked/GOOD/BAD'''
        if self.status=='Unchecked':
            self.status = 'GOOD'
        elif self.status=='GOOD':
            self.status = 'BAD'
        elif self.status=='BAD':
            self.status = 'Unchecked'
    
    def set_status(self, status):
        self.status=status
        
    @property
    def coil_locs_dewar(self):
        return pyctf.getHC.getHC(op.join(self.fname, op.basename(self.fname).replace('.ds','.hc')), 'dewar')
    
    #Currently not working -- these get stripped out in BIDS
    @property
    def coil_locs_head(self):
        return pyctf.getHC.getHC(op.join(self.fname, op.basename(self.fname).replace('.ds','.hc')), 'head')

    @property    
    def event_counts(self):
        if not hasattr(self, 'raw'):
            self.load()
        return pd.DataFrame(self.raw.annotations).description.value_counts()

    def __repr__(self):
        tmp_ = f'megraw: {self.task} : {self.fname}'
        if hasattr(self, 'BADS'):
            if 'JUMPS' in self.BADS:
                bads_len = self.BADS['JUMPS']['CHANS'].__len__()
            else:
               bads_len='Untested' 
        else:
            bads_len='Untested'
        if bads_len !=0:
            tmp_ += f' :: JUMPS: {bads_len}'
        return tmp_
            
#%%
class meglist_class:
    def __init__(self, subject=None, bids_root=None):
        dsets = glob.glob(f'{op.join(bids_root, subject, "**", "*.ds")}',
                          recursive=True)
        dsets.extend(
            path for path in glob.glob(op.join(bids_root, subject, '**', '*_meg.fif'),
                                       recursive=True)
            if all(not entity.startswith('split-') or entity == 'split-01'
                   for entity in op.basename(path).split('_'))
        )
        tmp = [qa_megraw_object(i) for i in dsets if not self._is_hzfile(i) ]
        self.meg_list = tmp
        self.meg_emptyroom = [i for i in self.meg_list if i.is_emptyroom]
    
    def _is_hzfile(self, fname):
        if op.basename(fname) in ['hz.ds', 'hz2.ds']:
            return True
        elif op.basename(fname).startswith('hz_t'):
            return True
        else:
            return False
    
    def _pick_meg_from_list(self, choice_quote='Choice:\n', add_allchoice=False, 
                            idx=None):
        if idx != None:
            # Don't show the prompt - this is useful for GUI
            return self.meg_list[idx]
        for idx, dset in enumerate(self.meg_list):
            print(f'{idx}: {dset.fname}')
        if add_allchoice==True:
            print(f'{idx+1}: Choose all datasets')
        if choice_quote.replace(' ','').endswith('\n'):
            choice_quote+='\n'
        dset_idx = int(input(choice_quote))
        if str(dset_idx) == str(idx+1):
            return 'all'
        else:
            return self.meg_list[dset_idx]
    
    def plot_meg(self, idx=None, hp=None, lp=None, montage=None, f_mains=False,
                 browser_backend=None, block=False):
        if browser_backend is not None:
            mne.viz.set_browser_backend(browser_backend)
        if idx == None:
            dset = self._pick_meg_from_list('Enter the number associated with the MEG dataset to plot: ')
        else:
            dset = self.meg_list[idx]
        dset.load()
        self.current_meg_dset = dset.raw.copy()
        if montage != None:
            if type(montage) != list:
                _tmp = montage(self.current_meg_dset)  #Call the function to eval montage
                montage = _tmp
            if len(montage) < 80:
                num_chans = len(montage)
            else:
                num_chans = 20 
            self.current_meg_dset.pick_channels(montage, ordered=True)
            
            # Conditionally Filter 60Hz if notch button checked.  
            self.current_meg_dset.load_data()
            # Check if any main "M" channels available - notch will fail
            misc_only=True if len([i for i in montage if i.startswith('M')])==0 else False
            if (f_mains!=False) and (not misc_only): self.current_meg_dset.notch_filter(float(f_mains), n_jobs=n_jobs)
            
            # Plot
            test_plot = self.current_meg_dset.plot(
                highpass=hp,
                lowpass=lp,
                n_channels=num_chans,
                block=block,
            )
        else:
            self.current_meg_dset.load_data()
            # Conditionally filter 60hz if notch button checked
            if f_mains!=False: self.current_meg_dset.notch_filter(float(f_mains), n_jobs=n_jobs)
            # Plot
            test_plot = self.current_meg_dset.plot(
                highpass=hp,
                lowpass=lp,
                block=block,
            )
        return test_plot
    
    @property
    def meg_count(self):
        return len(self.meg_list)
    
class qa_mri_class:    
    def __init__(self, subject=None, bids_root=None):
        mr_list = glob.glob(f'{op.join(bids_root, subject,"**", "anat/*")}', recursive=True)
        all_mri_list = []
        for i in mr_list:
            if (i[-4:]=='.nii') or (i[-7:]=='.nii.gz'):
                all_mri_list.append(i)
        self.all_mris = all_mri_list
        if len(self.all_mris)==0:
            self.mri = None
            self.mri_json_qa = 'No MRIs'
        elif len(self.all_mris)==1:
            self.mri = self.all_mris[0]
            self.mri_json = self._get_matching_mr_json()
        else:
            self.mri = 'Multiple'
            self.mri_json_qa = 'Undetermined - Multiple MRIs'
        
        if (self.mri != 'Multiple') and (self.mri != None):
            self._valid_fids()
            
    def mri_selection_override(self, override_mri=None):
        if override_mri == None:
            for idx, fname in enumerate(self.all_mris):
                print(f'{idx}: {fname}')
            fname_idx = int(input('Choose an MRI to use in processing:\n'))
            self.mri = self.all_mris[fname_idx]
        else:
            self.mri = override_mri
        self.mri_json = self._get_matching_mr_json()
        assert len(self.mri_json)>3
        self._valid_fids()
        print('Updated MRI')
    
    def _get_matching_mr_json(self):
        if self.mri.endswith('.nii'):
            self.mri_json = self.mri.replace('.nii','.json')
        else:
            self.mri_json = self.mri.replace('.nii.gz','.json')
        return self.mri_json
        
        
    def _sort_T1(self):
        pass
    
    def _valid_fids(self):
        import json
        if not op.exists(self.mri_json):
            self.mri_json_qa = 'No MRI JSON'
            return 
        with open(self.mri_json) as f:
            json_data = json.load(f)
        if 'AnatomicalLandmarkCoordinates' not in json_data.keys():
            self.mri_json_qa = 'BAD'
            return
        fids = json_data['AnatomicalLandmarkCoordinates']
        fids_keys = sorted(fids.keys())
        if fids_keys == ['LPA', 'NAS', 'RPA']:
            self.mri_json_qa = 'GOOD'
        else:
            self.mri_json_qa = 'BAD'

    def check_fs_recon(self):
        '''
        Returns status of freesurfer reconstruction
    
        Parameters
        ----------
        subjid : str
            Subject ID
        subjects_dir : str
            Freesurfer subjects dir
    
        Returns
        -------
        out_dict: dict
            
    
        '''
        logfile = op.join(self.subjects_dir, self.subject, 'scripts', 'recon-all.log')
        if not op.exists(logfile):
            finished = False
            started = False
            fs_success_line = ''
        else:
            started = True
            fs_success_line = _read_last_line(logfile)
        if 'finished without error' in fs_success_line:
            finished = True
        else:
            finished = False
        has_lhpial = os.path.exists(op.join(self.subjects_dir, self.subject, 'surf', 'lh.pial'))
        has_rhpial = os.path.exists(op.join(self.subjects_dir, self.subject, 'surf', 'rh.pial'))
        out_dict = dict(fs_success = finished,
                        fs_started = started,
                    lhpial = has_lhpial, 
                    rhpial = has_rhpial)
        return out_dict
        

class _subject_bids_info(qa_mri_class, meglist_class):
    '''Subject Status Mixin of MRI and MEG classes'''
    def __init__(self, subject, bids_root=None, subjects_dir=None, 
                 deriv_project=None):
        if subject[0:4]=='sub-':
            self.subject = subject
            self.bids_id = subject[4:]
        else:
            self.subject = 'sub-'+subject
            self.bids_id = subject
        if bids_root==None:
            self.bids_root = os.getcwd()
        else:
            self.bids_root = op.abspath(op.expanduser(os.fspath(bids_root)))
        if deriv_project == None:
            self.deriv_project = 'nihmeg'
        else:
            self.deriv_project = deriv_project
        self._set_project_paths()
        
        if not op.exists(op.join(self.bids_root, self.subject)):
            raise ValueError(f'Subject {self.subject} does not exist in {self.bids_root}')
        
        if subjects_dir==None:
            self.subjects_dir = op.join(self.bids_root, 'derivatives','freesurfer','subjects')
        else:
            self.subjects_dir = subjects_dir
        
        # MEG Component
        meglist_class.__init__(self, self.subject, self.bids_root)
        
        # MRI Component
        qa_mri_class.__init__(self, subject=self.subject, bids_root=self.bids_root)
        
        # Freesurfer Component
        self.fs_recon = self.check_fs_recon()

    def _set_project_paths(self):
        """Set paths derived from the current BIDS root and project name."""
        self.deriv_root = op.join(
            self.bids_root, 'derivatives', self.deriv_project)
        self.qa_output_dir = op.join(
            self.bids_root, 'derivatives', 'megQA')
        self.qa_default_fname = op.join(
            self.qa_output_dir, self.subject + '.yml')

    def to_dict(self):
        """Return a versioned safe-YAML representation of this subject."""
        data = {'schema_version': CFG_VERSION}
        data.update(_object_yaml_attributes(self))
        data['meg_list'] = [meg_dset.to_dict() for meg_dset in self.meg_list]
        return data

    @classmethod
    def from_dict(cls, data, bids_root=None, subjects_dir=None):
        """Build a subject object from a versioned YAML mapping."""
        if not isinstance(data, dict):
            raise ValueError('megQA YAML must contain a mapping at the top level')
        schema_version = data.get('schema_version')
        if schema_version is None:
            raise ValueError('megQA YAML is missing schema_version')
        try:
            schema_version = float(schema_version)
        except (TypeError, ValueError) as error:
            raise ValueError('megQA schema_version must be numeric') from error
        if schema_version > CFG_VERSION:
            raise ValueError(
                f'megQA schema version {schema_version} is newer than the '
                f'supported version {CFG_VERSION}')

        subject = data.get('subject')
        stored_root = data.get('bids_root')
        requested_root = bids_root if bids_root is not None else stored_root
        if not isinstance(subject, str) or not subject:
            raise ValueError('megQA YAML requires a non-empty subject')
        if requested_root is None:
            raise ValueError('megQA YAML requires bids_root')

        meg_data = data.get('meg_list', [])
        if not isinstance(meg_data, list):
            raise ValueError('megQA YAML meg_list must be a list')

        requested_root = op.abspath(
            op.expanduser(os.fspath(requested_root)))
        if not op.exists(op.join(requested_root, subject)):
            raise ValueError(
                f'Subject {subject} does not exist in {requested_root}')

        # Loading persisted state should not call __init__: that constructor
        # deliberately scans the BIDS tree and is reserved for creating or
        # explicitly rebuilding megQA records.
        instance = cls.__new__(cls)
        hydration_root = (
            stored_root if stored_root is not None else requested_root)
        instance.subject = subject
        instance.bids_id = (
            subject[4:] if subject.startswith('sub-') else subject)
        instance.bids_root = hydration_root
        instance.deriv_project = data.get('deriv_project') or 'nihmeg'
        instance.subjects_dir = data.get('subjects_dir') or op.join(
            hydration_root, 'derivatives', 'freesurfer', 'subjects')
        instance.all_mris = []
        instance.mri = None
        instance.mri_json_qa = 'No MRIs'

        _apply_yaml_attributes(
            instance, data,
            skip={'schema_version', 'meg_list', 'meg_emptyroom'})
        instance.meg_list = [
            qa_megraw_object.from_dict(item) for item in meg_data
        ]
        for dataset in instance.meg_list:
            dataset.rel_path = op.abspath(op.join(hydration_root, dataset.rel_path))
        instance.meg_emptyroom = [
            item for item in instance.meg_list if item.is_emptyroom
        ]

        loaded_root = op.abspath(op.expanduser(os.fspath(instance.bids_root)))
        if loaded_root != requested_root or subjects_dir is not None:
            instance.update_bids_root(
                requested_root, subjects_dir=subjects_dir)
        else:
            instance.bids_root = requested_root
            instance._set_project_paths()
            if instance.mri not in (None, 'Multiple'):
                instance.mri_json = instance._get_matching_mr_json()
                instance._valid_fids()
            instance._reload_info()
        return instance

    @staticmethod
    def _replace_bids_root(path, old_bids_root, new_bids_root):
        """Move a stored path when it is contained by the old BIDS root."""
        if path is None or path == 'Multiple' or old_bids_root is None:
            return path
        try:
            path = os.fspath(path)
            old_bids_root = op.abspath(
                op.expanduser(os.fspath(old_bids_root)))
        except TypeError:
            return path

        path_abs = op.abspath(op.expanduser(path))
        try:
            is_within_old_root = (
                op.commonpath([path_abs, old_bids_root]) == old_bids_root)
        except ValueError:
            is_within_old_root = False

        if not is_within_old_root:
            return path

        relative_path = op.relpath(path_abs, old_bids_root)
        return op.normpath(op.join(new_bids_root, relative_path))

    def update_bids_root(self, bids_root, subjects_dir=None, validate=True):
        """Update paths after moving a BIDS project to a new root.

        Parameters
        ----------
        bids_root : path-like
            New location of the BIDS project.
        subjects_dir : path-like, optional
            New FreeSurfer subjects directory. If omitted, an existing
            ``subjects_dir`` below the old BIDS root is moved with the project,
            while an external directory is left unchanged.
        validate : bool
            Require the subject directory to exist below the new root.

        Returns
        -------
        self
            The updated subject object.
        """
        new_bids_root = op.abspath(op.expanduser(os.fspath(bids_root)))
        old_bids_root = getattr(self, 'bids_root', None)
        replace_path = _subject_bids_info._replace_bids_root

        if validate and not op.exists(op.join(new_bids_root, self.subject)):
            raise ValueError(
                f'Subject {self.subject} does not exist in {new_bids_root}')

        self.bids_root = new_bids_root
        self._set_project_paths()

        if subjects_dir is not None:
            self.subjects_dir = op.abspath(
                op.expanduser(os.fspath(subjects_dir)))
        elif hasattr(self, 'subjects_dir'):
            self.subjects_dir = replace_path(
                self.subjects_dir, old_bids_root, self.bids_root)
        else:
            self.subjects_dir = op.join(
                self.bids_root, 'derivatives', 'freesurfer', 'subjects')

        for meg_dset in self.meg_list:
            meg_dset.rel_path = replace_path(
                meg_dset.rel_path, old_bids_root, self.bids_root)
            meg_dset.fname = op.basename(meg_dset.rel_path)
            if hasattr(meg_dset, 'raw'):
                del meg_dset.raw
        self.meg_emptyroom = [
            meg_dset for meg_dset in self.meg_list
            if meg_dset.is_emptyroom
        ]
        if hasattr(self, 'current_meg_dset'):
            del self.current_meg_dset

        self.all_mris = [
            replace_path(
                mri, old_bids_root, self.bids_root)
            for mri in self.all_mris
        ]
        self.mri = replace_path(
            self.mri, old_bids_root, self.bids_root)
        if self.mri not in (None, 'Multiple'):
            self.mri_json = self._get_matching_mr_json()
            self._valid_fids()

        self.fs_recon = self.check_fs_recon()
        return self
        
    def _reload_info(self):
        self.fs_recon = self.check_fs_recon()
        
    def proc_freesurfer(self): 
        cmd = f"export SUBJECTS_DIR={self.subjects_dir}; recon-all -all -i {self.mri} -s {self.subject}" 
        os.makedirs(self.subjects_dir, exist_ok=True)
        outcode = run_sbatch(cmd, mem=6, threads=2, time="24:00:00", 
                             logdir=op.join(self.bids_root, 'logdir'), logfile_prefix=f'fs_recon_{self.subject}')
        return outcode    
    
    def plot_mri_fids(self):
        ''' Open a triaxial image of the fiducial locations'''
        from nih2mne.utilities.qa_fids import plot_fids_qa
        return plot_fids_qa(
            subjid=self.subject,
            bids_root=self.bids_root,
            outfile=False,
            block=False,
            mri_override=[self.mri],
        )

    
    def plot_3D_coreg(self, idx=None):
        dset = self._pick_meg_from_list(choice_quote='Enter the number associated with the MEG dataset to plot coreg: \n',
                                        idx=idx)
        dset.load()
        # Resolve linked BIDS directories before asking MNE-BIDS to locate
        # sidecars, but preserve the final filename because DataLad files may
        # themselves be symlinks to non-BIDS-named git-annex objects.
        meg_path = _resolve_linked_bids_path(dset.rel_path)
        mri_path = _resolve_linked_bids_path(self.mri)
        bids_path = mne_bids.get_bids_path_from_fname(meg_path, check=False)
        t1_bids_path = mne_bids.get_bids_path_from_fname(mri_path, check=False)
        extra_params = {'system_clock': 'ignore'} if meg_path.endswith('.ds') else {}
        trans = mne_bids.get_head_mri_trans(bids_path, t1_bids_path=t1_bids_path,
                                            extra_params=extra_params,
                                            fs_subject=self.subject, fs_subjects_dir=self.subjects_dir)
        fids_path = op.join(self.subjects_dir, self.subject, 'bem',
                            f'{self.subject}-fiducials.fif')
        if op.exists(fids_path):
            _mrifidval=True
        else:
            _mrifidval=False
        try:
            mne.viz.plot_alignment(dset.raw.info, 
                                   trans=trans,subject=self.subject, 
                                   subjects_dir = self.subjects_dir, 
                                   dig=True, mri_fiducials=_mrifidval)
        except:
            print('Initial plotting failed - turned off dig and mri_fiducials')
            mne.viz.plot_alignment(dset.raw.info, 
                                   trans=trans,subject=self.subject, 
                                   subjects_dir = self.subjects_dir, 
                                   dig=False, mri_fiducials=False)

    @property
    def info(self):
        tmp = f'Subject {self.subject}\n'
        tmp += f'MEG Scans: {self.meg_count}\n'
        if len(self.meg_emptyroom) == 0:
            tmp += 'MEG Emptyroom: None\n'
        else:
            tmp += f'MEG Emptyroom: ({len(self.meg_emptyroom)})\n'
            for i in self.meg_emptyroom:
                tmp += f'   {i.fname}\n'
        tmp += f'MRI Used: {self.mri}\n'
        tmp += f'MRI fiducials: {self.mri_json_qa}\n'
        if self.fs_recon['fs_success']==True:
            tmp += 'Freesurfer: Successful Recon'
        else:
            if self.fs_recon['fs_started']==False:
                tmp += 'Freesurfer: Has not been performed'
            else:
                logfile = op.join(self.subjects_dir, self.subject, 'scripts', 'recon-all.log')
                tmp += f'Freesurfer: ERROR : Check log {logfile}'
        return tmp
    
    def mri_preproc(self, surf=True, fname=None):
        '''
        Perform mri preprocessing  (bem / src / trans / fwd models)
        If an fname is provided, this dataset will be run, otherwise a menu
        with the different runs will be provided to choose.
        
        fname can be "all" to loop over all meg datasets, ignoring emptyroom

        Parameters
        ----------
        surf : BOOL, optional
            Surface (True) or Volumetric (False). The default is True.
        fname : str, optional
            Path to meg dataset. The default is None.

        Raises
        ------
        ValueError
            If no freesurfer, this will raise an error.

        Returns
        -------
        qa_megraw_object or "all"

        '''
        
        if self.fs_recon['fs_started'] != True:
            raise ValueError('Freesurfer processing of the data has not been performed')
        if (self.fs_recon['fs_success'] != True) and (surf==True):
            raise ValueError('Freesurfer did not complete successfully')
        if fname == None:
            dset = self._pick_meg_from_list(choice_quote='Pick an index to process the MEG src/fwd/trans/bem: \n',
                                            add_allchoice=True)
        else:
            dset = fname

        if dset == 'all':
            dsets = self.meg_list
        else:
            dsets = [dset]
        del dset
        
        for dset in dsets:
            failed_mripreproc={}
            try:
                if dset.is_emptyroom:
                    continue
                bids_path_meg = mne_bids.get_bids_path_from_fname(dset.fname)
                deriv_path =  bids_path_meg.copy().update(root=self.deriv_root, check=False)
                deriv_path.directory.mkdir(parents=True, exist_ok=True)
                mripreproc(bids_path=bids_path_meg,
                           t1_bids_path= mne_bids.get_bids_path_from_fname(self.mri, check=False),
                           deriv_path = deriv_path, 
                           surf=surf, subjects_dir=self.subjects_dir)
            except BaseException as e:
                failed_mripreproc[dset] = str(e)
        if len(failed_mripreproc) > 0:
            import json
            import datetime
            print(failed_mripreproc)
            logdir = op.join(self.deriv_root, 'logdir')
            if not op.exists(logdir): os.mkdir(logdir)
            dateval = datetime.datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
            logfile = op.join(logdir, f'mripreproc_{dateval}.json')
            with open(logfile, 'w') as f:
                json.dump(failed_mripreproc, f)
                
                   
    def __repr__(self):
        return self.info
    
    def save(self, fname=None, overwrite=False, *, preserve_meg_bads=False):
        """Save subject state, optionally keeping manual bads from the current YAML."""
        os.makedirs(self.qa_output_dir, exist_ok=True)
        if fname == None:
            fname = self.qa_default_fname
        
        #Remove fully loaded meg before saving
        for meg_dset in self.meg_list:
            if hasattr(meg_dset, 'raw'):
                del meg_dset.raw
        
        fname_exists = op.exists(fname)
        if fname_exists and overwrite==False:
            overwrite = input(f'{fname} exists. \n Do you want to write over (y/n): \n')
            if overwrite[0].lower()=='y':
                overwrite=True
            else:
                return
            
        with _lock_megqa_yaml(fname) as locked_fname:
            if not overwrite and locked_fname.exists():
                return
            data = self.to_dict()
            saved_bads = {}
            if preserve_meg_bads and locked_fname.exists():
                previous = _megqa_entries(_read_megqa_yaml(locked_fname), self.bids_root)
                for path, entry in _megqa_entries(data, self.bids_root).items():
                    if path in previous:
                        bads = entry.setdefault('BADS', {})
                        _copy_manual_bads(bads, previous[path].get('BADS', {}))
                        saved_bads[path] = bads
            _write_megqa_yaml(locked_fname, data)

        for dataset in self.meg_list:
            if dataset.rel_path in saved_bads:
                _copy_manual_bads(dataset.BADS, saved_bads[dataset.rel_path])
        if overwrite:
            print(f'Overwrote: {fname}')

    @staticmethod
    def collect_meg_bads(edited_raw, bad_channels, source_raw):
        """Collect the bad marks that will be stored for a browser edit."""
        visible_channels = set(edited_raw.ch_names)
        hidden_bads = [ch for ch in source_raw.info['bads'] if ch not in visible_channels]
        segments = []
        for raw in (edited_raw, source_raw):
            for annotation in raw.annotations:
                if not _is_bad_segment(annotation['description']):
                    continue
                channels = annotation.get('ch_names', ())
                if raw is source_raw:
                    channels = [ch for ch in channels if ch not in visible_channels]
                    if not channels:
                        continue
                segment = {
                    'onset': float(annotation['onset'] - raw.first_time),
                    'duration': float(annotation['duration']),
                    'description': str(annotation['description']),
                }
                if channels:
                    segment['ch_names'] = list(channels)
                segments.append(segment)
        # Browser picks can supply NumPy strings, which safe_dump cannot encode.
        return _as_yaml_data({
            'channels': list(dict.fromkeys([*bad_channels, *hidden_bads])),
            'segments': segments,
        }, 'BADS')

    def save_meg_bads(self, rel_path, edited_raw, bad_channels, source_raw):
        """Save browser edits to the YAML entry for the plotted recording."""
        dataset = next(item for item in self.meg_list if item.rel_path == rel_path)
        edits = self.collect_meg_bads(edited_raw, bad_channels, source_raw)
        with _lock_megqa_yaml(self.qa_default_fname) as fname:
            try:
                data = _read_megqa_yaml(fname)
            except FileNotFoundError:
                data = self.to_dict()
            entry = _megqa_entries(data, self.bids_root).get(op.abspath(rel_path))
            if entry is None:
                raise ValueError(f'No megQA entry for {rel_path}')
            entry.setdefault('BADS', {}).update(edits)
            _write_megqa_yaml(fname, data)
        dataset.BADS.update(edits)
    
        
        


def _megqa_filenames(subject, bids_root):
    qa_dir = op.join(bids_root, 'derivatives', 'megQA')
    return (
        op.join(qa_dir, subject + '.yml'),
        op.join(qa_dir, subject + '.pkl'),
    )


def _normalize_loaded_subject(bids_info, subject, bids_root,
                              subjects_dir=None, deriv_project=None):
    """Normalize current paths and fill defaults on a loaded subject."""
    requested_root = op.abspath(op.expanduser(os.fspath(bids_root)))
    if not isinstance(bids_info, _subject_bids_info):
        loaded_attributes = getattr(bids_info, '__dict__', None)
        if not isinstance(loaded_attributes, dict):
            raise ValueError('legacy megQA pickle does not contain an object')
        current = _subject_bids_info(
            subject=subject,
            bids_root=requested_root,
            subjects_dir=subjects_dir,
            deriv_project=deriv_project,
        )
        for key, value in loaded_attributes.items():
            if key not in _YAML_TRANSIENT_ATTRIBUTES:
                setattr(current, key, value)
        bids_info = current

    bids_info.subject = subject
    bids_info.bids_id = subject[4:]
    if not hasattr(bids_info, 'deriv_project'):
        bids_info.deriv_project = deriv_project or 'nihmeg'
    if not hasattr(bids_info, 'meg_list'):
        bids_info.meg_list = []

    loaded_root = op.abspath(op.expanduser(os.fspath(
        getattr(bids_info, 'bids_root', requested_root))))
    if loaded_root != requested_root or subjects_dir is not None:
        bids_info.update_bids_root(
            requested_root, subjects_dir=subjects_dir)
    else:
        bids_info.bids_root = requested_root
        bids_info._set_project_paths()
        bids_info.meg_emptyroom = [
            item for item in bids_info.meg_list if item.is_emptyroom
        ]
        if hasattr(bids_info, 'current_meg_dset'):
            del bids_info.current_meg_dset
        if bids_info.mri not in (None, 'Multiple'):
            bids_info.mri_json = bids_info._get_matching_mr_json()
            bids_info._valid_fids()
        bids_info._reload_info()
    return bids_info


def load_megqa_file(subject, bids_root, subjects_dir=None,
                    deriv_project=None):
    """Load a subject megQA YAML file, migrating a legacy pickle if needed."""
    if subject[0:4] != 'sub-':
        subject = 'sub-' + subject
    bids_root = op.abspath(op.expanduser(os.fspath(bids_root)))
    yaml_fname, pickle_fname = _megqa_filenames(subject, bids_root)

    if op.exists(yaml_fname):
        try:
            data = _read_megqa_yaml(yaml_fname)
            if isinstance(data, dict) and data.get('subject') != subject:
                raise ValueError(
                    f'YAML subject {data.get("subject")!r} does not match '
                    f'filename subject {subject!r}')
            return _subject_bids_info.from_dict(
                data, bids_root=bids_root, subjects_dir=subjects_dir)
        except Exception as error:
            raise ValueError(
                f'Could not load megQA YAML {yaml_fname}: {error}') from error

    if op.exists(pickle_fname):
        try:
            with open(pickle_fname, 'rb') as f:
                bids_info = dill.load(f)
            bids_info = _normalize_loaded_subject(
                bids_info,
                subject=subject,
                bids_root=bids_root,
                subjects_dir=subjects_dir,
                deriv_project=deriv_project,
            )
            bids_info.save()
            return bids_info
        except Exception as error:
            raise ValueError(
                f'Could not migrate legacy megQA pickle '
                f'{pickle_fname}: {error}') from error

    raise FileNotFoundError(
        f'megQA file does not exist: {yaml_fname}')


def subject_bids_info(subject=None, bids_root=None, subjects_dir=None,
                      deriv_project=None, force_update=False):
    '''
    Main entrypoint for subject bids infor (Factory method) to initialize 
    subject_bids_info class. This is necessary to be able to preload 
    saved projects

    Parameters
    ----------
    subject : str, required
        Subject ID. The default is None.
    bids_root : str, optional
        Path. The default is None.
    subjects_dir : str, optional
        Override Freesurfer subjects dir. The default is None.
    deriv_project : str, optional
        Project output in derivatives folder. The default is None.
    force_update : TYPE, optional
        DESCRIPTION. The default is False.

    Returns
    -------
    QA object
        QA object for BIDS.

    '''
    if subject[0:4]!='sub-':
        subject = 'sub-'+subject
    yaml_fname, pickle_fname = _megqa_filenames(subject, bids_root)
    if not force_update and (
            op.exists(yaml_fname) or op.exists(pickle_fname)):
        return load_megqa_file(
            subject=subject,
            bids_root=bids_root,
            subjects_dir=subjects_dir,
            deriv_project=deriv_project,
        )

    bids_info = _subject_bids_info(
        subject=subject,
        bids_root=bids_root,
        subjects_dir=subjects_dir,
        deriv_project=deriv_project,
    )
    bids_info.save(overwrite=True, preserve_meg_bads=True)
    return bids_info


def reinitialize_megqa_files(bids_root, subjects=None, subjects_dir=None,
                             deriv_project=None):
    """Rebuild megQA subject YAML files from the current BIDS tree.

    This discards the stored subject objects and rescans the MEG, MRI, JSON,
    derivatives, and FreeSurfer paths below ``bids_root``. Manual MEG bads
    are retained for matching dataset paths.

    Parameters
    ----------
    bids_root : path-like
        Current location of the BIDS project.
    subjects : str or iterable of str, optional
        Subjects to rebuild. Values may include or omit the ``sub-`` prefix.
        By default, every ``sub-*`` directory in ``bids_root`` is rebuilt.
    subjects_dir : path-like, optional
        Override for the FreeSurfer subjects directory.
    deriv_project : str, optional
        Project output directory name below ``derivatives``.

    Returns
    -------
    rebuilt : OrderedDict
        Reinitialized subject objects keyed by their ``sub-*`` IDs.
    """
    bids_root = op.abspath(op.expanduser(os.fspath(bids_root)))
    if not op.isdir(bids_root):
        raise ValueError(f'BIDS root does not exist: {bids_root}')

    if subjects is None:
        subjects = sorted(
            entry.name for entry in os.scandir(bids_root)
            if entry.is_dir() and entry.name.startswith('sub-')
        )
    elif isinstance(subjects, (str, os.PathLike)):
        subjects = [os.fspath(subjects)]
    else:
        subjects = list(subjects)

    if len(subjects) == 0:
        raise ValueError(f'No subject directories found in {bids_root}')

    rebuilt = OrderedDict()
    for subject in subjects:
        subject = op.basename(os.fspath(subject).rstrip(op.sep))
        bids_info = subject_bids_info(
            subject=subject,
            bids_root=bids_root,
            subjects_dir=subjects_dir,
            deriv_project=deriv_project,
            force_update=True,
        )
        rebuilt[bids_info.subject] = bids_info
    return rebuilt


def reinitialize_megqa_pickles(bids_root, subjects=None, subjects_dir=None,
                               deriv_project=None):
    """Compatibility alias for :func:`reinitialize_megqa_files`."""
    return reinitialize_megqa_files(
        bids_root=bids_root,
        subjects=subjects,
        subjects_dir=subjects_dir,
        deriv_project=deriv_project,
    )


def update_meqQA_file_cmdline_interface():
    """Command-line interface for rebuilding megQA YAML files."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Rebuild megQA YAML files from the current BIDS tree.')
    parser.add_argument(
        'bids_root',
        help='Current BIDS project root.')
    parser.add_argument(
        '--subject',
        dest='subjects',
        action='append',
        help='Subject to rebuild; repeat for multiple subjects. Default: all.')
    parser.add_argument(
        '--subjects-dir',
        help='Override the FreeSurfer subjects directory.')
    parser.add_argument(
        '--deriv-project',
        help='Project output directory name below derivatives.')
    args = parser.parse_args()

    rebuilt = reinitialize_megqa_files(
        bids_root=args.bids_root,
        subjects=args.subjects,
        subjects_dir=args.subjects_dir,
        deriv_project=args.deriv_project,
    )
    print(f'Reinitialized {len(rebuilt)} megQA YAML file(s).')


class _bids_subject_list():
    def __init__(self, subject_list, bids_root):
        for subject in subject_list:
            self.subjects={}
            self.subjects[subject]= subject_bids_info( subject=subject, bids_root=bids_root)
    
    def __repr__(self):
        return [i.subject for i in self.subjects]
            
# class dotdict(dict):
#     """dot.notation access to dictionary attributes"""
#     __getattr__ = dict.get
#     __setattr__ = dict.__setitem__
#     __delattr__ = dict.__delitem__
        

#%%    
#For initializing and maintaining a larger project
# This will loop over all subjects and save out the pkl file.
# TODO: 
    # Make dot accessible subject with object attributes - Munch does not allow that
class bids_project():
    def __init__(self, bids_root=None, project_root=None, force_update=False):
        _subjects = glob.glob('sub-*', root_dir=bids_root)
        self.subjects = OrderedDict()  
        self.error_subjects= []
        self.bids_root = bids_root
        if project_root == None:
            self.project_root = op.join(self.bids_root, 'derivatives', 'nihmeg')
        for subject in _subjects:
            try:
                tmp_ = subject_bids_info( subject=subject, bids_root=bids_root, 
                                         force_update=force_update)
                self.subjects[subject] = tmp_
                if not op.exists(tmp_.qa_default_fname): tmp_.save()
            except BaseException as e:
                print(f'Error reading {subject}: \n {str(e)}')
                self.error_subjects.append(subject)
        
        self._fs_status()
        self.compile_issues()
    
    def __repr__(self):
        txt = f'BIDS root: {self.bids_root}\n'
        txt += f'Project root: {self.project_root}\n'
        txt += f'There are {len(self.subjects)} subjects in BIDS folder {op.basename(self.bids_root)}\n'
        if len(self.error_subjects) > 0:
            txt += f'!! There were {len(self.error_subjects)} subject errors during reading !!\n'
        #Freesurfer
        s_1, f_1, ns_1 = len(self.fs_recon['success']), len(self.fs_recon['failed']), len(self.fs_recon['notStarted'])
        txt += f'Freesurfer:: (Success {s_1}) / (Failed {f_1}) / (NotStarted {ns_1})\n' 
        
        # MRIs
        txt += '\n########## ISSUES ##########\n'
        txt += f'MRI: {len(self.issues["MRI"])} \n'
        txt += f'MRI FIDS: {len(self.issues["MRI_FIDS"])} \n'
        txt += f'Freesurfer: {f_1+ns_1}'

        return txt
    
    def compile_issues(self):
        self.issues = OrderedDict()
        self.issues['MRI'] = [i.subject for i in self.subjects.values() if i.mri in ['Multiple',None]]
        self.issues['MRI_FIDS'] = [i.subject for i in self.subjects.values() if i.mri_json_qa == 'GOOD']
        
        self.issues['Freesurfer_failed'] = self.fs_recon['failed']
        self.issues['Freesurfer_notStarted'] = self.fs_recon['notStarted']
        # self.issues['Bad_Subjects'] = 
        
    def run_anat_pipeline(self):
        return None
        
    
    
    def _fs_status(self):
        self.fs_recon = {}
        self.fs_recon['success'] = []
        self.fs_recon['failed'] = []
        self.fs_recon['notStarted'] = []
        for subj_id in self.subjects.keys():
            bidsi = self.subjects[subj_id]
            if bidsi.fs_recon['fs_started']==False:
                self.fs_recon['notStarted'].append(bidsi.subject)
                continue
            if bidsi.fs_recon['fs_success']==True:
                self.fs_recon['success'].append(bidsi.subject)
            else:
                self.fs_recon['failed'].append(bidsi.subject)
    

        
        
        
