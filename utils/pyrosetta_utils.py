'''
PyRosetta based utilities.

PyRosetta is initialised lazily (once, on first use) with INIT_FLAGS, so
importing this module is cheap and does not clash with scripts that call
pyrosetta.init themselves.
'''

import pyrosetta

INIT_FLAGS = "-beta_nov16 -mute all"

_initialised = False


def ensure_pyrosetta_initialised(flags: str = INIT_FLAGS):
    '''Initialise PyRosetta once per process.'''
    global _initialised
    if not _initialised:
        pyrosetta.init(flags)
        _initialised = True


def _as_pose(pose):
    '''Return a pose, loading it from a pdb path if needed.'''
    ensure_pyrosetta_initialised()
    if isinstance(pose, pyrosetta.rosetta.core.pose.Pose):
        return pose
    return pyrosetta.pose_from_pdb(str(pose))


def get_dssp(pose) -> str:
    '''
    Calculate the DSSP secondary structure string (H / E / L) of a protein.

    pose - a PyRosetta pose or a path to a pdb file
    '''
    pose = _as_pose(pose)

    dssp = pyrosetta.rosetta.core.scoring.dssp.Dssp(pose).get_dssp_secstruct()

    pose.clear()

    return dssp


def get_surface_apolar_fraction(pose) -> float:
    '''
    Fraction of surface residues (LayerSelector, surface layer) that are apolar
    (A, F, I, M, L, W, V, Y). Modified from Casper's code.

    pose - a PyRosetta pose or a path to a pdb file
    '''
    pose = _as_pose(pose)

    layer_sel = pyrosetta.rosetta.core.select.residue_selector.LayerSelector()
    layer_sel.set_layers(pick_core=False, pick_boundary=False, pick_surface=True)
    surface_res = layer_sel.apply(pose)

    apolar_res = ['ALA', 'PHE', 'ILE', 'MET', 'LEU', 'TRP', 'VAL', 'TYR']

    exp_apol_count = 0
    total_count = 0

    for i in range(1, len(surface_res) + 1):
        if surface_res[i]:
            if pose.residue(i).name() in apolar_res:
                exp_apol_count += 1
            total_count += 1

    if total_count == 0:
        return 0.0

    return round(exp_apol_count / total_count, 4)
