'''
Global parameters for the SPARC pipeline.

Set the global parameters here. run_sparc_design.ipynb does `import params`
and uses `params.config` (a sparc.config.PipelineConfig), whose `.paths` gives
the location of every intermediate file.

The input/output locations can be overridden without editing this file with the
environment variables SPARC_WORKING_DIR, SPARC_OUTPUT_DIR and
SPARC_SUBMISSION_DIR (useful for test runs), e.g.

    SPARC_OUTPUT_DIR=/path/to/test/output jupyter nbconvert --execute ...

The external software is expected where install_sparc.sh installs it (the
directory it was run from, default the repository root). Set
SPARC_SOFTWARE_DIR if it was installed elsewhere, or override single tools
below.
'''
import os
import sys

# the repository root (this directory, containing utils/ and sparc/)
repo_dir = os.path.dirname(os.path.abspath(__file__))

if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

from sparc.config import PipelineConfig  # noqa: E402

########## directories

# inputs
input_dir = os.path.join(repo_dir, 'input')
input_structure_dir = os.path.join(input_dir, '01_input_structure')

# working - for large numbers of files (ideally on a scratch filesystem)
working_dir = os.environ.get('SPARC_WORKING_DIR', os.path.join(repo_dir, 'working'))

# output - for saving selected files
output_dir = os.environ.get('SPARC_OUTPUT_DIR', os.path.join(repo_dir, 'output'))

# submission scripts
submission_scripts_dir = os.environ.get('SPARC_SUBMISSION_DIR', os.path.join(repo_dir, 'submission_scripts'))

########## software
# defaults are in sparc.config.ToolPaths; uncomment to use another install, e.g.
# rfd_aa_dir = '/path/to/rf_diffusion_all_atom'
# ligand_mpnn_dir = '/path/to/LigandMPNN'
# colabdesign_params = '/path/to/params'
# af3_script = '/path/to/alphafold3/run_alphafold.py'
# af3_model_dir = '/path/to/alphafold3/models'
# af3_db_dir = '/path/to/alphafold3/databases'
# conda_env_af3 = 'Sparc_AF3'

########## ligand variables

# path to ideal ligand for isomerisation
ideal_ligand = os.path.join(input_dir, '3pqr_E_RET.mol2')
ligand_name = 'RET'

########## design variables

# number of new residues to diffuse on the 5 helical bundle
new_res_length = 33

# minimum length to consider a helix as being part of the helical bundle
minimum_helical_length = 22

# residue numbers of the retinal binding lysine and its glutamate counterion
# (identical for all the 5 helical bundle inputs)
lys_index = 76
glu_index = 93

########## the config object used by run_sparc_design.ipynb

config = PipelineConfig.from_params(sys.modules[__name__])
paths = config.paths
