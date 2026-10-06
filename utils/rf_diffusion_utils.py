'''
Utilities for preparing, running and parsing RFdiffusion All-Atom (RFdiffusionAA).

- isomerize              - swap the ligand in a pdb for a different conformer
                           (e.g. 11-cis -> all-trans retinal), aligned on a few atoms
- create_rfd_aa_command  - build the apptainer command line for one RFdiffusionAA run
- get_rfdiff_pdbs        - list finished designs (pdb + trb) in an output directory
- load_trb, get_fixed_positions - read the .trb metadata of a design
'''

import glob
import os
import shutil

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from utils.analysis import n_clashes, rmsd
from utils.common import make_directory


def isomerize(mol2_file: str, pdb_file: str, ligand: str, atoms_to_align: list,
              remove_covalent: bool = True, verbose: bool = False):
    """
    Replace the ligand in a pdb file by a provided conformer. (Nicolas Goldbach)

    mol2_file: str, path to the mol2 file with the target conformation
    pdb_file: str, path to the pdb file with the protein in complex with the ligand
    ligand: str, residue name of the ligand
    atoms_to_align: list, atom names to align on (they should not move between
                    the two conformers, e.g. the atoms around the Schiff base)
    remove_covalent: bool, whether to remove all bonds from ligand to protein
    verbose: bool

    The target conformer is aligned onto the ligand in the pdb on atoms_to_align,
    then every ligand atom in the pdb is moved to the matching (by atom name)
    position of the aligned conformer.

    Returns:
        rdkit molecule object (protein + isomerized ligand)
        rmsd of the aligned atoms
        rmsd of the isomerized ligand (to input ligand)
        clashes of isomerized ligand with protein CA atoms
    """

    target_mol = Chem.MolFromMol2File(mol2_file)
    mol = Chem.MolFromPDBFile(pdb_file, sanitize=False)

    if target_mol is None:
        raise ValueError(f'RDKit could not read the ligand file {mol2_file}')
    if mol is None:
        raise ValueError(f'RDKit could not read the pdb file {pdb_file}')

    # these should have only one conformer
    mol_conf = mol.GetConformer()
    target_conf = target_mol.GetConformer()

    # map atom names to atom indices for the ligand in both molecules
    ligand_atoms = {'pdb': {}, 'ref': {}}
    for atom in mol.GetAtoms():
        atom_info = atom.GetPDBResidueInfo()
        if atom_info.GetResidueName() == ligand:
            ligand_atoms['pdb'][atom_info.GetName().strip()] = atom.GetIdx()

    for atom in target_mol.GetAtoms():
        ligand_atoms['ref'][atom.GetPropsAsDict()['_TriposAtomName']] = atom.GetIdx()

    if not ligand_atoms['pdb']:
        raise ValueError(f'Ligand {ligand} not found in {pdb_file}')

    missing = [name for name in ligand_atoms['pdb'] if name not in ligand_atoms['ref']]
    if missing:
        raise ValueError(f'Ligand atoms {missing} in {pdb_file} have no match in {mol2_file}')

    # atom map is [(probe, ref), (probe, ref), ...]
    atom_map = [[ligand_atoms['ref'][atom_name], ligand_atoms['pdb'][atom_name]] for atom_name in atoms_to_align]
    alignment_rmsd = rdMolAlign.AlignMol(
        prbMol=target_mol,
        refMol=mol,
        atomMap=atom_map
    )
    if verbose:
        print('aligned atoms', atoms_to_align, 'with rmsd', round(alignment_rmsd, 4), 'A')

    # calculate the rms over all ligand atoms after alignment
    coordinates_1 = []
    coordinates_2 = []
    for atom_name in ligand_atoms['pdb']:
        pos1 = mol_conf.GetAtomPosition(ligand_atoms['pdb'][atom_name])
        pos2 = target_conf.GetAtomPosition(ligand_atoms['ref'][atom_name])
        coordinates_1.append([pos1.x, pos1.y, pos1.z])
        coordinates_2.append([pos2.x, pos2.y, pos2.z])

    full_ligand_rmsd = rmsd(np.array(coordinates_1), np.array(coordinates_2))

    # update the ligand atom coordinates
    for atom_name in ligand_atoms['pdb']:
        old_position = mol_conf.GetAtomPosition(ligand_atoms['pdb'][atom_name])
        new_position = target_conf.GetAtomPosition(ligand_atoms['ref'][atom_name])
        mol_conf.SetAtomPosition(ligand_atoms['pdb'][atom_name], new_position)
        if verbose:
            print('updated position', atom_name, 'from', (old_position.x, old_position.y, old_position.z),
                  'to', (new_position.x, new_position.y, new_position.z))

    # remove any bonds between the ligand and the protein (e.g. the Schiff base)
    remove_bonds = []
    if remove_covalent:
        for atom_index in ligand_atoms['pdb'].values():
            atom = mol.GetAtomWithIdx(atom_index)
            for bond in atom.GetBonds():
                start_atom = bond.GetBeginAtom()
                end_atom = bond.GetEndAtom()
                start_res = start_atom.GetPDBResidueInfo().GetResidueName()
                end_res = end_atom.GetPDBResidueInfo().GetResidueName()

                if start_res != ligand or end_res != ligand:
                    remove_bonds.append((start_atom.GetIdx(), end_atom.GetIdx()))

    if remove_bonds:
        rwm = Chem.RWMol(mol)
        for bond_pair in remove_bonds:
            rwm.RemoveBond(*bond_pair)
            if verbose:
                print('removed bond', *bond_pair)
        mol = rwm.GetMol()

    # clashes of the isomerized ligand with the protein CA atoms
    mol_conf = mol.GetConformer()
    ligand_atom_coord = []
    protein_ca_coord = []
    for atom in mol.GetAtoms():
        atom_info = atom.GetPDBResidueInfo()
        if atom_info.GetResidueName() == ligand:
            ligand_atom_coord.append(mol_conf.GetAtomPosition(atom.GetIdx()))
        if atom_info.GetName().strip() == 'CA':
            protein_ca_coord.append(mol_conf.GetAtomPosition(atom.GetIdx()))

    ligand_atom_coord = np.array([[*pos] for pos in ligand_atom_coord])
    protein_ca_coord = np.array([[*pos] for pos in protein_ca_coord])
    prot_ligand_clashes = n_clashes(ligand_atom_coord, protein_ca_coord, d_0=0, r_0=1.15)

    return mol, round(alignment_rmsd, 3), round(full_ligand_rmsd, 3), round(prot_ligand_clashes, 4)


def get_rfdiff_pdbs(directory):
    '''
    Return the (sorted) pdb files in an RFdiffusion output directory that have
    an associated .trb file.

    A pdb without a trb is an unfinished run: these are moved to
    <directory>/incomplete so that they are excluded from scoring.
    '''

    pdbs = glob.glob(f'{directory}/*.pdb')

    print(f'Found {len(pdbs)} PDB files in {directory}')
    print('Checking for the associated trb files')

    no_trb_file = [file for file in pdbs if not os.path.exists(file.replace('.pdb', '.trb'))]

    if not no_trb_file:
        print('All files have an associated trb file')
    else:
        incomplete_dir = os.path.join(directory, 'incomplete')
        make_directory(incomplete_dir)

        print(f'Found {len(no_trb_file)} files without an associated trb file')
        print(f'Moving {len(no_trb_file)} incomplete PDB files to: {incomplete_dir}')

        for file in no_trb_file:
            shutil.move(file, os.path.join(incomplete_dir, os.path.basename(file)))

    pdbs = sorted(glob.glob(f'{directory}/*.pdb'))

    print(f'{len(pdbs)} completed RFdiffusion runs in {directory}')

    return pdbs


def load_trb(file: str) -> dict:
    '''
    Load the .trb (pickled metadata) file of an RFdiffusion design.

    Accepts either the .trb file or the matching .pdb file.
    '''
    root, extension = os.path.splitext(file)

    if extension not in ['.pdb', '.trb']:
        raise ValueError(f'File {file} must be of type .pdb or .trb')

    trb_file = root + '.trb'

    if not os.path.isfile(trb_file):
        raise FileNotFoundError(f'No trb file found for {file}')

    return np.load(trb_file, allow_pickle=True)


def get_fixed_positions(file):
    '''
    Get the fixed (motif) positions of a design from its trb file.

    returns positions in pdb indexing (1 indexed):
        reference_fixed - fixed positions in the input structure
        new_fixed - the same positions in the design

    accepts either a trb file, or a pdb file
    '''
    trb = load_trb(file)

    reference_fixed = [x + 1 for x in trb['con_ref_idx0']]
    new_fixed = [x + 1 for x in trb['con_hal_idx0']]

    return reference_fixed, new_fixed


def create_rfd_aa_command(
        input_pdb: str,
        contig: str,
        partial_diffusion: bool,
        diffuser_T: int,
        rfd_aa_dir: str,
        out_prefix: str,
        ligand_name: str,
        num_designs: int,
        guide_scale: int,
        guide_decay: str,
        hydra_run_dir: str,
        potential: str = None,
        startnum: int = 0,
        inpaint_seq: str = None
) -> str:
    """
    Create a command for running RFdiffusion All-Atom (apptainer container on
    SCITAS kuma) from the provided inputs.

    input_pdb: path to the input pdb (protein + ligand)
    contig: contig string, e.g. '33,28,A29-109,33,A143-153'
    partial_diffusion: use diffuser.partial_T instead of diffuser.T
    diffuser_T: number of diffusion steps (or partial diffusion steps)
    rfd_aa_dir: install directory (contains the weights, container and run_inference.py)
    out_prefix: output prefix of the designs (<prefix>_<n>.pdb)
    ligand_name: residue name of the ligand to diffuse around
    num_designs: number of designs for this run
    guide_scale, guide_decay, potential: guiding potential settings (potential=None disables)
    hydra_run_dir: where hydra writes its logs
    startnum: number of the first design
    inpaint_seq: contig of residues whose sequence is masked (None disables)

    returns the command as a single string
    """

    ckpt_path = os.path.join(rfd_aa_dir, 'RFDiffusionAA_paper_weights.pt')
    container = os.path.join(rfd_aa_dir, 'rf_se3_diffusion.sif')
    script = os.path.join(rfd_aa_dir, 'run_inference.py')

    diffuser = 'partial_T' if partial_diffusion else 'T'

    inpainting = f" contigmap.inpaint_seq=[\\'{inpaint_seq}\\']" if inpaint_seq else ""

    if potential:
        potential_set = (f" potentials.guiding_potentials=[\\'{potential}\\'] potentials.guide_scale={guide_scale} "
                         f"potentials.guide_decay={guide_decay}")
    else:
        potential_set = ""

    # bind the top level directories of every path used, so they are visible inside the container
    top_dirs = sorted({'/' + os.path.abspath(path).split(os.sep)[1]
                       for path in [input_pdb, out_prefix, hydra_run_dir, rfd_aa_dir]})
    binds = ' '.join(f'--bind {d}:{d}' for d in top_dirs)

    command = (
        f"apptainer run {binds} --nv {container} -u {script} "
        f"hydra.run.dir={hydra_run_dir} diffuser.{diffuser}={diffuser_T} "
        f"inference.deterministic=False inference.ckpt_path={ckpt_path} inference.align_motif=True inference.output_prefix={out_prefix} "
        f"inference.input_pdb={input_pdb} inference.ligand={ligand_name} inference.num_designs={num_designs} inference.design_startnum={startnum} "
        f"contigmap.contigs=[\\'{contig}\\']{inpainting}{potential_set}"
    )

    return command
