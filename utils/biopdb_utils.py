'''
Biopython (Bio.PDB) based structure utilities.

Most functions accept either a Bio.PDB.Model.Model or a path to a pdb file. If
a path is given, the first model of the file is loaded.

Groups of functions:

- selections: get_ca_atoms, get_ligand_atoms, get_ligand_coords, get_sequence
- measurements: compute_protein_ligand_sasa, find_hbond_partners,
  find_ligand_contacts, align_pdbs
- editing: split_protein_on_loop, change_ligand_chain, move_chains,
  write_multistate_pdb
- secondary structure strings: find_helices, find_loop_to_delete
'''

import warnings

import numpy as np

import Bio.PDB
from Bio import BiopythonWarning
from Bio.PDB import MMCIFParser, NeighborSearch, PDBParser, Superimposer
from Bio.PDB.Chain import Chain
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Selection import unfold_entities
from Bio.SeqUtils import seq1

from utils.analysis import vector_to_x

pdb_parser = PDBParser(QUIET=True)
mmcif_parser = MMCIFParser(QUIET=True)
super_imposer = Superimposer()
pdb_io = PDBIO()


def load_model(model, structure_id: str = 'sample'):
    '''
    Return a Bio.PDB model.

    model - a Bio.PDB.Model.Model (returned unchanged) or a path to a .pdb /
            .cif file (the first model is loaded)
    structure_id - id given to the structure when loading from a file
    '''
    if isinstance(model, Bio.PDB.Model.Model):
        return model

    path = str(model)
    parser = mmcif_parser if path.endswith('.cif') else pdb_parser
    return parser.get_structure(structure_id, path)[0]


# =============================================================================
# Selections
# =============================================================================

def get_ca_atoms(model, chain_id='A'):
    '''
    Get all the CA atoms (in residue order) for one chain of a Bio.PDB model.

    Residues without a CA atom (e.g. ligands) are skipped.
    '''
    model = load_model(model)

    ca_atoms = []

    for chain in model.get_chains():
        if chain.id == chain_id:
            for residue in chain:
                if 'CA' in residue:
                    ca_atoms.append(residue['CA'])

    return ca_atoms


def get_ligand_atoms(model, ligand_name):
    '''Return all atoms of residues named ligand_name (any chain).'''
    model = load_model(model)

    ligand_atoms = []

    for chain in model.get_chains():
        for residue in chain:
            if residue.resname == ligand_name:
                ligand_atoms.extend(residue.get_atoms())

    return ligand_atoms


def get_ligand_coords(model, ligand_name):
    '''Return the coordinates of all atoms of residues named ligand_name, shape (N, 3).'''
    return np.array([atom.get_coord() for atom in get_ligand_atoms(model, ligand_name)])


def get_sequence(model):
    '''
    Return the one letter sequence of each chain as a list of letters.

    {'A': ['M', 'K', ...], 'B': [...]}

    Hetero residues (ligands, waters) are skipped.
    '''
    model = load_model(model)

    sequence_dict = {}

    for chain in model:
        sequence_dict[chain.id] = [seq1(residue.resname) for residue in chain if residue.id[0] == " "]

    return sequence_dict


# =============================================================================
# Measurements
# =============================================================================

def compute_protein_ligand_sasa(model, ligand_name):
    '''
    Compute the SASA (Shrake-Rupley, residue level) for a protein-ligand complex.

    The ligand must be present exactly once.

    returns protein_sasa (summed over all residues, including the ligand), ligand_sasa
    '''
    model = load_model(model)

    ShrakeRupley().compute(model, level="R")

    protein_sasa = sum(r.sasa for r in model.get_residues())

    ligand_in_complex = [res for res in model.get_residues() if res.get_resname() == ligand_name]
    if len(ligand_in_complex) != 1:
        raise ValueError(f'Expected exactly one copy of ligand {ligand_name}, found {len(ligand_in_complex)}')

    return protein_sasa, ligand_in_complex[0].sasa


def find_hbond_partners(model, to_atoms, cutoff=5):
    '''
    Find potential hydrogen bond partners (Tyr OH and Ser OG atoms) within
    cutoff Angstrom of each of the atoms in to_atoms.

    model - Bio.PDB model or path
    to_atoms - list of Bio.PDB atoms to search around (e.g. Lys NZ)
    cutoff - search radius in Angstrom

    returns
        hbond_dict - list of {'Y72': distance} dictionaries, one per partner found
        hbond_residues - list of the residue numbers of the partners
    '''
    model = load_model(model)

    ns = NeighborSearch(unfold_entities(model, 'A'))  # 'A' = atom level

    hbond_dict = []
    hbond_residues = []

    for item in to_atoms:
        for atom in ns.search(item.coord, cutoff):
            if atom.get_id() in ('OH', 'OG'):
                residue = atom.get_parent()
                res_id = f'{seq1(residue.get_resname())}{residue.id[1]}'
                hbond_dict.append({res_id: atom - item})
                hbond_residues.append(residue.id[1])

    return hbond_dict, hbond_residues


def find_ligand_contacts(model, ligand_name: str, cutoff: float = 4.5) -> list:
    """
    Find the protein residues with any atom within cutoff of the ligand.

    model: Bio.PDB model or path to a pdb
    ligand_name: str, residue name of the ligand
    cutoff: float, distance cutoff in Angstrom

    returns a sorted list of residue numbers
    """
    model = load_model(model)

    xyz_protein = []
    xyz_ligand = []
    protein_residues = []

    for chain in model.get_chains():
        for atom in chain.get_atoms():
            hetero_flag = atom.get_full_id()[3][0].strip()
            if hetero_flag != '' and ligand_name in hetero_flag:
                xyz_ligand.append(atom.get_coord())
            else:
                xyz_protein.append(atom.get_coord())
                protein_residues.append(atom.get_full_id()[3][1])

    if not xyz_ligand:
        raise ValueError(f'Ligand {ligand_name} not found in model')

    xyz_protein = np.array(xyz_protein)
    xyz_ligand = np.array(xyz_ligand)

    # pairwise distances, shape (n_protein_atoms, n_ligand_atoms)
    dgram = np.sqrt(np.sum((xyz_protein[:, None, :] - xyz_ligand[None, :, :]) ** 2, axis=-1))

    mask = np.any(dgram < cutoff, axis=1)
    interacting_residues = [protein_residues[i] for i in range(len(protein_residues)) if mask[i]]

    return sorted(set(interacting_residues))


def align_pdbs(ref_model, sample_model) -> float:
    """
    Superimpose the CA atoms of all protein residues of sample_model onto
    ref_model and return the CA RMSD. sample_model is moved.

    ref_model, sample_model: Bio.PDB models or paths to pdb / cif files. Both
    must have the same number of protein residues.
    """
    ref_model = load_model(ref_model, 'reference')
    sample_model = load_model(sample_model, 'sample')

    def ca_atoms(model):
        # skip HETATM residues (ligands, waters)
        return [residue['CA'] for residue in model.get_residues() if residue.get_full_id()[3][0] == " "]

    ref_atoms = ca_atoms(ref_model)
    sample_atoms = ca_atoms(sample_model)

    if len(ref_atoms) != len(sample_atoms):
        raise ValueError(f"Cannot align: {len(ref_atoms)} reference atoms vs {len(sample_atoms)} sample atoms")

    super_imposer.set_atoms(ref_atoms, sample_atoms)
    super_imposer.apply(sample_model.get_atoms())

    return super_imposer.rms


# =============================================================================
# Editing structures
# =============================================================================

def move_chains(chains: list, vector: list) -> None:
    """
    Translate chains by vector.

    chains: list of Bio.PDB.Chain objects to translate
    vector: list, [x, y, z]
    """
    rotation = np.identity(3)

    for chain in chains:
        for atom in chain.get_atoms():
            atom.transform(rotation, vector)


def split_protein_on_loop(pdb_file, loop_residues, output_file):
    """
    Take an input single chain (A) pdb file and delete a loop, splitting the
    protein into two chains (A and B), renumbering chain A to be indexed from 1.

    pdb_file - input pdb
    loop_residues - list of residue numbers of the loop to delete, e.g. [34, 35, 36]
    output_file - where to save the split pdb

    The N-terminal section (before the loop) becomes chain B, the C-terminal
    section stays chain A (to match the numbering of the starting structure).

    returns output_file
    """
    sample = pdb_parser.get_structure('pdb', pdb_file)[0]

    # the new helix that will be remade into chain B, and the loop to be deleted
    new_helix = []
    to_delete = []

    for residue in sample.get_residues():
        if residue.get_id()[1] < loop_residues[0]:
            new_helix.append(residue)
        elif residue.get_id()[1] in loop_residues:
            to_delete.append(residue)

    for chain in sample:
        if chain.id == 'A':
            for res in new_helix + to_delete:
                chain.detach_child(res.get_id())

            # renumber chain A to be 1 indexed
            residue_n = 1
            for residue in chain:
                if residue.id[0] == " ":
                    residue.id = (residue.id[0], residue_n, residue.id[2])
                    residue_n += 1

    # reattach the N-terminal section as chain B
    new_chain = Chain("B")
    sample.add(new_chain)

    for res in new_helix:
        new_chain.add(res)

    pdb_io.set_structure(sample)
    pdb_io.save(output_file, write_end=True, preserve_atom_numbering=True)

    return output_file


def change_ligand_chain(model, ligand_name, source_chain, dest_chain):
    '''
    Move all residues named ligand_name from source_chain to dest_chain (in place).
    '''
    chains = {chain.id: chain for chain in model.get_chains()}

    for chain_id in (source_chain, dest_chain):
        if chain_id not in chains:
            raise KeyError(f'Chain {chain_id} not found in model (chains: {list(chains)})')

    chain_x = chains[source_chain]
    chain_y = chains[dest_chain]

    for residue in list(chain_x):
        if residue.resname == ligand_name:
            chain_x.detach_child(residue.get_id())
            chain_y.add(residue)


def write_multistate_pdb(states: list, output: str = 'multistate.pdb') -> dict:
    """
    Create a multistate pdb file for running multistate LigandMPNN.

    states: list, list of paths to pdbs with the different states
    output: str, path where to save the multistate pdb file

    Each state is centred at the origin and then translated 200 A along x per
    state index, so that states do not interact. Chains that clash with names
    already used are renamed to the next free letter.

    Returns a dictionary with the input chains matched to the renamed chains in
    the multistate pdb file:

    {'A':['A', 'C'], 'B':['B']}

    where the input states had chain A and B and the renamed chains in the new
    PDB are A, C and B. The states can be multi-chain inputs and some chains
    may be missing in one of the states (e.g. peptide-bound and apo state).

    Note that in the input pdb files for the different states the chains must
    be named identically to ensure selecting the right residues in fixed
    positions and tied positions during MPNN.
    """

    structures = [pdb_parser.get_structure(f'state_{i}', state) for i, state in enumerate(states)]

    merged = Bio.PDB.Structure.Structure('merged')
    merged.add(Bio.PDB.Model.Model(0))

    taken_chains = []
    chain_mappings = {}
    translation_vector = np.array([200, 0, 0])  # x, y, z

    available_chains = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')

    for i, structure in enumerate(structures):
        centralize = vector_to_x(structure.center_of_mass(), [0, 0, 0])
        translate = np.multiply(i, translation_vector)

        for chain in list(structure[0].get_chains()):

            input_chain = chain.id
            if chain.get_id() in taken_chains:
                # renaming a chain to an id used by a sibling in its (old) parent
                # structure warns, but the chain is only used in the merged structure
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', BiopythonWarning)
                    chain.id = available_chains.pop(0)

            # record the chain changes for fixing positions during design later
            chain_mappings.setdefault(input_chain, []).append(chain.id)

            merged[0].add(chain)
            taken_chains.append(chain.get_id())
            if i == 0:
                available_chains = [c for c in available_chains if c not in taken_chains]

            # move the state to [0, 0, 0], then away from the other states
            move_chains([chain], centralize)
            if i != 0:
                move_chains([chain], translate)

    io = PDBIO()
    io.set_structure(merged)
    io.save(output)

    return chain_mappings


# =============================================================================
# Secondary structure strings (DSSP)
# =============================================================================

def find_helices(dssp: str) -> list:
    '''
    Find the helices in a DSSP string.

    returns a list of helices, each a list of consecutive 0-indexed positions
    with DSSP code 'H'
    '''
    helices = []
    helix = []

    for i, code in enumerate(dssp):
        if code == 'H':
            helix.append(i)
        elif helix:
            helices.append(helix)
            helix = []

    # a helix that runs to the end of the string
    if helix:
        helices.append(helix)

    return helices


def find_loop_to_delete(dssp, min_helix_length, stop_at_res=None, expected_helices=6):
    '''
    Find the loop between the first and second helix of a helical bundle.

    dssp - DSSP string of the (single chain) protein
    min_helix_length - helices shorter than this are ignored
    stop_at_res - if given, residues from this index onwards are never returned
                  (so that only the newly added residues can be deleted)
    expected_helices - number of long helices required

    returns np.nan if the protein does not have exactly expected_helices long
    helices, otherwise the list of 0-indexed loop positions between helix 1 and 2
    '''
    long_helices = [x for x in find_helices(dssp) if len(x) >= min_helix_length]

    if len(long_helices) != expected_helices:
        return np.nan

    loop_start_pos = long_helices[0][-1]
    loop_end_pos = long_helices[1][0]

    residues_to_delete = list(range(loop_start_pos + 1, loop_end_pos))

    if stop_at_res is not None:
        residues_not_to_delete = set(range(stop_at_res + 1, len(dssp)))
        residues_to_delete = [x for x in residues_to_delete if x not in residues_not_to_delete]

    return residues_to_delete
