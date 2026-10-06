'''
Pipeline configuration.

PipelineConfig holds every user-facing setting (directories, ligand, design
variables, software install locations). It is normally built from
params.py with PipelineConfig.from_params(params).

PipelinePaths derives the location of every intermediate directory, log file
and task file from the config, so that each pipeline step finds the outputs of
the previous one in a single, consistent place.

Directory layout
----------------
<output_dir>/                       (small, selected files)
    00_logging/                     csv logs of every step + slurm logs
    01_isomerized_input/            inputs with the ligand isomerized
    02_rfd_aa/{backbones,cleaned,split}/   filtered backbones
    03_multistate_mpnn/{multistate_pdbs,jsons,seqs}/
    04_af2/                         filtered AF2 models
    04_af3/                         filtered AF3 models
<working_dir>/                      (many, large files - ideally on a scratch filesystem)
    02_rfd_aa/{cleaned,split}/      all RFdiffusionAA designs
    03_multistate_mpnn/pre_processing/
    04_af2/                         all AF2 predictions
    05_af3/{input,output}/{monomer,complex}/
<submission_scripts_dir>/           *.tasks and *.sh slurm scripts
'''

import os
import shutil
import sys
from dataclasses import dataclass, field, fields

from utils.common import make_directory

# the repository root (containing utils/ and sparc/)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# where install_sparc.sh installed the external software (the directory it was run from)
SOFTWARE_DIR = os.environ.get('SPARC_SOFTWARE_DIR', REPO_DIR)


def default_conda_sh() -> str:
    '''
    conda.sh of the conda installation running this python, sourced in the
    slurm scripts to make `conda activate` available.
    '''
    conda_exe = os.environ.get('CONDA_EXE') or shutil.which('conda')
    if conda_exe:
        conda_base = os.path.dirname(os.path.dirname(os.path.realpath(conda_exe)))
    else:
        # sys.prefix is <conda_base>/envs/<env> inside an environment, <conda_base> otherwise
        conda_base = sys.prefix
        if os.path.basename(os.path.dirname(conda_base)) == 'envs':
            conda_base = os.path.dirname(os.path.dirname(conda_base))
    return os.path.join(conda_base, 'etc', 'profile.d', 'conda.sh')


@dataclass
class ToolPaths:
    '''
    Install locations of the external software used by the pipeline. The
    defaults are where install_sparc.sh puts them (in SOFTWARE_DIR); override
    any of them in params.py.
    '''

    # RFdiffusion All-Atom (contains the weights, the apptainer image and run_inference.py)
    rfd_aa_dir: str = os.path.join(SOFTWARE_DIR, 'rf_diffusion_all_atom')

    # LigandMPNN, modified to accept the *_multi json inputs for symmetry residues/weights
    ligand_mpnn_dir: str = os.path.join(SOFTWARE_DIR, 'LigandMPNN')

    # AlphaFold2 parameters for ColabDesign
    colabdesign_params: str = os.path.join(SOFTWARE_DIR, 'params')

    # AlphaFold3 (the weights and databases are not downloaded by install_sparc.sh)
    af3_script: str = os.path.join(SOFTWARE_DIR, 'alphafold3', 'run_alphafold.py')
    af3_model_dir: str = os.path.join(SOFTWARE_DIR, 'alphafold3', 'models')
    af3_db_dir: str = os.path.join(SOFTWARE_DIR, 'alphafold3', 'databases')

    # conda: the script to source, and the environments for each tool
    conda_sh: str = field(default_factory=default_conda_sh)
    conda_env_rfd_aa: str = 'Sparc'
    conda_env_design: str = 'Sparc'
    conda_env_af3: str = 'Sparc_AF3'


@dataclass
class PipelineConfig:
    '''
    All settings shared by more than one pipeline step.

    Step specific settings (diffusion sweep, filters, MPNN settings, ...) live
    with the step classes and are set in run_sparc_design.ipynb.
    '''

    # inputs (should already exist)
    input_dir: str
    input_structure_dir: str

    # working directory for large numbers of files (ideally on scratch)
    working_dir: str

    # output directory for selected files and logs
    output_dir: str

    # where task files and slurm scripts are written
    submission_scripts_dir: str

    # ideal ligand conformer used for isomerisation, and the ligand residue name
    ideal_ligand: str
    ligand_name: str = 'RET'

    # number of new residues diffused on the N-terminus of the 5 helical bundle
    new_res_length: int = 33

    # minimum length to consider a helix as being part of the helical bundle
    minimum_helical_length: int = 22

    # residue numbers (in the 5 helical bundle) of the retinal binding lysine
    # (Schiff base) and its glutamate counterion - fixed for all inputs
    lys_index: int = 76
    glu_index: int = 93

    tools: ToolPaths = field(default_factory=ToolPaths)

    @classmethod
    def from_params(cls, params) -> 'PipelineConfig':
        '''
        Build a config from a params module (params.py) or any object
        with matching attribute names. Missing optional attributes keep their
        defaults.
        '''
        kwargs = {}
        for f in fields(cls):
            if f.name == 'tools':
                continue
            if hasattr(params, f.name):
                kwargs[f.name] = getattr(params, f.name)

        tool_kwargs = {f.name: getattr(params, f.name) for f in fields(ToolPaths) if hasattr(params, f.name)}

        return cls(tools=ToolPaths(**tool_kwargs), **kwargs)


    @property
    def paths(self) -> 'PipelinePaths':
        return PipelinePaths(self)

    def validate(self):
        '''Check that the inputs exist. Raises FileNotFoundError if not.'''
        for name in ['input_dir', 'input_structure_dir', 'ideal_ligand']:
            path = getattr(self, name)
            if not os.path.exists(path):
                raise FileNotFoundError(f'{name} does not exist: {path}')


class PipelinePaths:
    '''
    Every directory and file shared between pipeline steps, derived from a
    PipelineConfig. Nothing is created until make_dirs() is called.
    '''

    def __init__(self, config: PipelineConfig):
        self.config = config

        out = config.output_dir
        work = config.working_dir

        # ---- logging
        self.logging_dir = os.path.join(out, '00_logging')

        # ---- step 01: isomerisation and RFdiffusionAA setup
        self.isomerized_dir = os.path.join(out, '01_isomerized_input')
        self.isomerize_log = os.path.join(self.logging_dir, '01_isomerize_log.csv')
        self.diffusion_log = os.path.join(self.logging_dir, '02_partial_diffusion_input.csv')
        self.rfd_working_dir = os.path.join(work, '02_rfd_aa')
        self.rfd_output_dir = os.path.join(out, '02_rfd_aa')
        self.rfd_tasks = os.path.join(config.submission_scripts_dir, 'rf_diffusion_aa.tasks')
        self.rfd_script = os.path.join(config.submission_scripts_dir, 'rfdiffusion_aa.sh')

        # ---- step 02: backbone scoring
        self.rfd_cleaned_dir = os.path.join(self.rfd_working_dir, 'cleaned')
        self.rfd_split_dir = os.path.join(self.rfd_working_dir, 'split')
        self.backbone_scores = os.path.join(self.logging_dir, '03_backbone_scoring.csv')
        self.backbone_checkpoint = os.path.join(self.logging_dir, '03_backbone_scoring_checkpoint.txt')
        self.backbone_scores_filtered = os.path.join(self.logging_dir, '03_backbone_scoring_filtered.csv')

        # ---- step 03: multistate MPNN
        self.mpnn_output_dir = os.path.join(out, '03_multistate_mpnn')
        self.mpnn_working_dir = os.path.join(work, '03_multistate_mpnn')
        self.mpnn_pre_process_dir = os.path.join(self.mpnn_working_dir, 'pre_processing')
        self.multistate_pdbs_dir = os.path.join(self.mpnn_output_dir, 'multistate_pdbs')
        self.mpnn_jsons_dir = os.path.join(self.mpnn_output_dir, 'jsons')
        self.mpnn_seqs_dir = os.path.join(self.mpnn_output_dir, 'seqs')
        self.mpnn_log = os.path.join(self.logging_dir, '04_multistate_mpnn_log.csv')
        self.reference_pdb_log = os.path.join(self.logging_dir, '04_reference_pdb_log.csv')
        self.mpnn_tasks = os.path.join(config.submission_scripts_dir, 'multistate_mpnn.tasks')
        self.mpnn_script = os.path.join(config.submission_scripts_dir, 'multistate_mpnn.sh')

        # ---- step 04: AF2
        self.af2_working_dir = os.path.join(work, '04_af2')
        self.af2_output_dir = os.path.join(out, '04_af2')
        self.af2_scores = os.path.join(self.logging_dir, 'af2_scores.csv')
        self.af2_checkpoint = os.path.join(self.logging_dir, 'af2_checkpoint.txt')
        self.af2_scores_filtered = os.path.join(self.logging_dir, 'af2_scores_filtered.csv')
        self.af2_script = os.path.join(config.submission_scripts_dir, 'af2.sh')

        # ---- step 05/06: AF3
        self.af3_working_dir = os.path.join(work, '05_af3')
        self.af3_input_monomer_dir = os.path.join(self.af3_working_dir, 'input', 'monomer')
        self.af3_input_complex_dir = os.path.join(self.af3_working_dir, 'input', 'complex')
        self.af3_output_monomer_dir = os.path.join(self.af3_working_dir, 'output', 'monomer')
        self.af3_output_complex_dir = os.path.join(self.af3_working_dir, 'output', 'complex')
        self.af3_output_dir = os.path.join(out, '04_af3')
        self.af3_monomer_scores = os.path.join(self.logging_dir, 'af3_monomer_scores.csv')
        self.af3_complex_scores = os.path.join(self.logging_dir, 'af3_complex_scores.csv')
        self.af3_af2_scores = os.path.join(self.logging_dir, 'af3_and_af2_model_scores.csv')
        self.af3_af2_scores_filtered = os.path.join(self.logging_dir, 'af3_and_af2_model_scores_filtered.csv')
        self.af3_tasks = os.path.join(config.submission_scripts_dir, 'af3.tasks')
        self.af3_script = os.path.join(config.submission_scripts_dir, 'af3.sh')

        # ---- reference files in the input directory
        self.cis_retinal_template = os.path.join(config.input_dir, '1gzm_cis_retinal.pdb')
        self.trans_retinal_template = os.path.join(config.input_dir, '3pqr_trans_retinal.pdb')
        self.cis_retinal_ccd = os.path.join(config.input_dir, 'RET-cis_ccd.cif')

    def make_dirs(self, *names):
        '''
        Create directories by attribute name, e.g. make_dirs('logging_dir', 'isomerized_dir').
        With no arguments, creates the top level directories only.
        '''
        if not names:
            names = ('logging_dir',)
            make_directory(self.config.working_dir)
            make_directory(self.config.output_dir)
            make_directory(self.config.submission_scripts_dir)

        for name in names:
            make_directory(getattr(self, name))

    def __repr__(self):
        lines = [f'  {k} = {v}' for k, v in vars(self).items() if k != 'config']
        return 'PipelinePaths(\n' + '\n'.join(lines) + '\n)'
