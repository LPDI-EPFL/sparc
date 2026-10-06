'''
Step 02 - scoring, filtering and splitting the RFdiffusionAA backbones.

1. BackboneScorer: compare every design with its (non isomerised) starting
   structure and score it (resumable, written progressively to a csv):
       rmsd_fixed                  - RMSD of the fixed residues after alignment (sanity check, ~0)
       rmsd_moved                  - RMSD of the diffused helices (1 and/or 5)
       mean_ca_lddt                - CA lDDT of the original residues vs the start
       mean_ca_lddt_diffused       - CA lDDT of the diffused helices only
       protein_ligand_clashes      - clashes of the diffused residues with the retinal
       binder_receptor_ca_contacts - contacts of the new helix with the bundle
       binder_ligand_contacts      - contacts of the new helix with the retinal
       protein_sasa, ligand_sasa, rog, dssp
2. BackboneFilter: keep designs passing thresholds on these scores.
3. BundleSplitter: delete the loop between the new helix and helix 1 (found
   with DSSP) and make the new helix its own chain (B). Designs that do not
   have exactly 6 long helices are rejected.
4. save_backbones: copy the passing designs from scratch to the output directory.
'''

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer
from Bio.PDB.PDBIO import PDBIO
from tqdm import tqdm

from utils.analysis import compute_rog, lddt, n_clashes, n_contacts, rmsd
from utils.biopdb_utils import (change_ligand_chain, compute_protein_ligand_sasa, find_loop_to_delete,
                                get_ca_atoms, get_ligand_coords, split_protein_on_loop)
from utils.common import (get_reference_pdb, initialise_checkpoint_file, initialise_csv_file, make_directory,
                          read_checkpoint_file, save_from_scratch, update_checkpoint_file, write_to_csv)
from utils.pyrosetta_utils import get_dssp
from utils.rf_diffusion_utils import get_fixed_positions


class BackboneScorer:
    '''
    Score RFdiffusionAA designs against their starting structures.

    reference_dir - directory of the starting (non isomerised) structures; the
                    reference of <name>_isomerized_<run>_<n>.pdb is <name>.pdb
    ligand_name - residue name of the ligand
    new_res_length - number of residues added on the N-terminus
    cleaned_dir - where the cleaned pdbs (protein only, and protein + ligand in
                  chain A) are written
    '''

    COLUMNS = ['diffusion_path',
               'reference_pdb_path',
               'rmsd_fixed',
               'rmsd_moved',
               'mean_ca_lddt',
               'mean_ca_lddt_diffused',
               'protein_ligand_clashes',
               'binder_receptor_ca_contacts',
               'binder_ligand_contacts',
               'protein_sasa',
               'ligand_sasa',
               'rog',
               'cleaned_pdb',
               'cleaned_ligand_pdb',
               'dssp'
               ]

    # the fixed residues are aligned, so their RMSD should be ~0
    MAX_FIXED_RMSD = 1.0

    def __init__(self, reference_dir: str, ligand_name: str, new_res_length: int, cleaned_dir: str,
                 reference_split_on: str = '_isomerized_'):
        self.reference_dir = reference_dir
        self.ligand_name = ligand_name
        self.new_res_length = new_res_length
        self.cleaned_dir = cleaned_dir
        self.reference_split_on = reference_split_on

        self._parser = PDBParser(QUIET=True)
        self._pdb_io = PDBIO()
        self._references = {}

        make_directory(cleaned_dir)

    def _reference(self, reference_pdb: str):
        '''Load (and cache) a reference model.'''
        if reference_pdb not in self._references:
            reference_id = os.path.basename(reference_pdb).split('.pdb')[0]
            self._references[reference_pdb] = self._parser.get_structure(reference_id, reference_pdb)[0]
            print(f'Loaded reference PDB {reference_id}')
        return self._references[reference_pdb]

    def residue_selections(self, design_pdb: str, n_design: int, n_reference: int) -> dict:
        '''
        Residue selections (1-indexed, pdb numbering) of a design and its reference.

        new_residues - the residues added on the N-terminus
        new_existing_res - all design residues except the new ones
        new_moved_res - design residues that were diffused, excluding the new ones (helix 1 / 5)
        new_diffused_res - all design residues that were not fixed (moved + new)
        reference_fixed / new_fixed - fixed residues in the reference / design (from the trb)
        reference_moved_res - reference residues that were diffused
        '''
        reference_fixed, new_fixed = get_fixed_positions(design_pdb)
        new_fixed_set = set(new_fixed)
        reference_fixed_set = set(reference_fixed)

        new_residues = list(range(1, self.new_res_length + 1))
        new_residues_set = set(new_residues)

        new_protein_indices = range(1, n_design + 1)
        sel = dict(
            reference_fixed=reference_fixed,
            new_fixed=new_fixed,
            new_residues=new_residues,
            new_existing_res=[x for x in new_protein_indices if x not in new_residues_set],
            new_moved_res=[x for x in new_protein_indices if x not in new_fixed_set and x not in new_residues_set],
            new_diffused_res=[x for x in new_protein_indices if x not in new_fixed_set],
            reference_moved_res=[x for x in range(1, n_reference + 1) if x not in reference_fixed_set],
        )

        # the design should contain the reference plus the new residues. If not,
        # truncate the design selections at the C-terminus so that they can be compared
        difference = len(sel['new_moved_res']) - len(sel['reference_moved_res'])
        if difference > 0:
            print(f'Warning: {os.path.basename(design_pdb)} has {difference} more moved residues than the reference, '
                  f'truncating the selections')
            for key in ['new_moved_res', 'new_existing_res', 'new_diffused_res']:
                sel[key] = sel[key][:-difference]

        if len(sel['new_moved_res']) != len(sel['reference_moved_res']):
            raise ValueError(f"Residue lengths do not match for {design_pdb}: "
                             f"{len(sel['new_moved_res'])} != {len(sel['reference_moved_res'])}")

        return sel

    def score(self, design_pdb: str) -> dict:
        '''Score one design. Returns a dictionary with the keys in COLUMNS.'''

        scores = {'diffusion_path': design_pdb}

        reference_pdb = get_reference_pdb(design_pdb, self.reference_dir, split_on=self.reference_split_on)
        scores['reference_pdb_path'] = reference_pdb

        sample = self._parser.get_structure('sample', design_pdb)[0]
        reference = self._reference(reference_pdb)

        sample_ca = get_ca_atoms(sample)
        reference_ca = get_ca_atoms(reference)

        sel = self.residue_selections(design_pdb, len(sample_ca), len(reference_ca))

        def atoms(ca_atoms, residues):
            '''CA atoms of a list of residue numbers (pdb numbering -> 0 indexed)'''
            return [ca_atoms[i - 1] for i in residues]

        def coords(ca_atoms, residues):
            return np.array([atom.get_coord() for atom in atoms(ca_atoms, residues)])

        # ---- RMSD: align the fixed residues, then measure the moved residues
        super_imposer = Superimposer()
        super_imposer.set_atoms(atoms(reference_ca, sel['reference_fixed']), atoms(sample_ca, sel['new_fixed']))
        super_imposer.apply(sample.get_atoms())

        # should be a very small number - only validates the alignment
        rmsd_fixed = super_imposer.rms
        if rmsd_fixed >= self.MAX_FIXED_RMSD:
            raise ValueError(f'RMSD error: {design_pdb} fixed positions RMSD greater than 1: {rmsd_fixed}')

        # the number we care about (the new helix only exists in the design)
        rmsd_moved = rmsd(coords(reference_ca, sel['reference_moved_res']), coords(sample_ca, sel['new_moved_res']))

        scores['rmsd_fixed'] = rmsd_fixed
        scores['rmsd_moved'] = rmsd_moved

        # ---- CA lDDT: changes in local environment of the original residues
        lddt_arr = lddt(
            predicted_points=np.array([coords(sample_ca, sel['new_existing_res'])]),
            true_points=np.array([[atom.get_coord() for atom in reference_ca]]),
            true_points_mask=np.ones((1, len(reference_ca), 1)),
            per_residue=True,
            cutoff=15
        )[0]

        moved_pos = [x - 1 for x in sel['reference_moved_res']]  # 0 indexed
        scores['mean_ca_lddt'] = lddt_arr.mean()
        scores['mean_ca_lddt_diffused'] = lddt_arr[moved_pos].mean()

        # ---- clashes and contacts
        diffused_atom_coord = coords(sample_ca, sel['new_diffused_res'])
        new_atom_coord = coords(sample_ca, sel['new_residues'])
        existing_atom_coord = coords(sample_ca, sel['new_existing_res'])
        ligand_atom_coord = get_ligand_coords(sample, self.ligand_name)

        if len(ligand_atom_coord) == 0:
            raise ValueError(f'Ligand {self.ligand_name} not found in {design_pdb}')

        scores['protein_ligand_clashes'] = n_clashes(ligand_atom_coord, diffused_atom_coord, d_0=0, r_0=1.15)
        scores['binder_receptor_ca_contacts'] = n_contacts(existing_atom_coord, new_atom_coord, d_0=6, r_0=3)
        scores['binder_ligand_contacts'] = n_contacts(new_atom_coord, ligand_atom_coord, d_0=4, r_0=2.5)

        # ---- SASA and radius of gyration
        scores['protein_sasa'], scores['ligand_sasa'] = compute_protein_ligand_sasa(sample, self.ligand_name)
        scores['rog'] = compute_rog(np.array([atom.get_coord() for atom in sample.get_atoms()]), min_dist=0)

        # ---- cleaned pdbs
        # protein chain only, as input for PyRosetta (which fails on the ligand)
        basename = os.path.basename(design_pdb)
        cleaned_path = os.path.join(self.cleaned_dir, basename.replace('.', '_cleaned.'))
        self._pdb_io.set_structure(sample['A'])
        self._pdb_io.save(cleaned_path)

        # ligand moved into chain A, so that chain B can be used for the new helix
        cleaned_ligand_path = os.path.join(self.cleaned_dir, basename.replace('.', '_cleaned_ligand.'))
        change_ligand_chain(sample, ligand_name=self.ligand_name, source_chain='B', dest_chain='A')
        self._pdb_io.set_structure(sample)
        self._pdb_io.save(cleaned_ligand_path)

        scores['cleaned_pdb'] = cleaned_path
        scores['cleaned_ligand_pdb'] = cleaned_ligand_path
        scores['dssp'] = get_dssp(cleaned_path)

        return scores

    def score_all(self, pdbs: list, csv_log: str, checkpoint_file: str) -> pd.DataFrame:
        '''
        Score every pdb, appending to csv_log. Designs already listed in
        checkpoint_file are skipped, so this can be resumed after an interruption.

        returns the full (deduplicated) score dataframe
        '''
        initialise_csv_file(csv_log, self.COLUMNS)
        initialise_checkpoint_file(checkpoint_file)

        completed = read_checkpoint_file(checkpoint_file)
        todo = [file for file in pdbs if file not in completed]

        print(f'{len(pdbs) - len(todo)} backbones already scored, scoring {len(todo)}')

        for file in tqdm(todo):
            write_to_csv(csv_log, self.COLUMNS, self.score(file))
            update_checkpoint_file(checkpoint_file, file)

        return load_backbone_scores(csv_log)


def load_backbone_scores(csv_log: str) -> pd.DataFrame:
    '''Read the backbone scores, dropping duplicated rows.'''
    df = pd.read_csv(csv_log)
    df = df.drop_duplicates(subset='diffusion_path', keep='last').reset_index(drop=True)
    print(f'Read CSV file with {len(df)} rows')
    return df


@dataclass
class BackboneFilter:
    '''
    Thresholds for the backbone scores. Ranges are inclusive (pandas between).

    min_binder_receptor_ca_contacts - the new helix must pack against the bundle
    max_protein_ligand_clashes - the diffused residues must not clash with retinal
    mean_ca_lddt_diffused - the diffused helices must move, but not too much
    rmsd_moved - RMSD range of the diffused helices
    '''

    min_binder_receptor_ca_contacts: float = 120
    max_protein_ligand_clashes: float = 0.05
    mean_ca_lddt_diffused: Tuple[float, float] = (0.6, 0.7)
    rmsd_moved: Tuple[float, float] = (2, 13)

    def mask(self, df: pd.DataFrame) -> pd.Series:
        return ((df['binder_receptor_ca_contacts'] > self.min_binder_receptor_ca_contacts) &
                (df['protein_ligand_clashes'] < self.max_protein_ligand_clashes) &
                (df['mean_ca_lddt_diffused'].between(*self.mean_ca_lddt_diffused)) &
                (df['rmsd_moved'].between(*self.rmsd_moved)))

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        filtered = df[self.mask(df)].reset_index(drop=True).copy()
        print(f'After filtering there are {len(filtered)} backbones remaining in the dataset')
        return filtered


class BundleSplitter:
    '''
    Split the new N-terminal helix off into its own chain.

    The helices are found in the DSSP string. Designs must have exactly
    expected_helices helices of at least min_helix_length residues; the loop
    between the first and second helix is then deleted (only from the newly
    added residues, i.e. residues <= new_res_length) and the first helix
    becomes chain B.
    '''

    def __init__(self, min_helix_length: int, new_res_length: int, split_dir: str, expected_helices: int = 6):
        self.min_helix_length = min_helix_length
        self.new_res_length = new_res_length
        self.split_dir = split_dir
        self.expected_helices = expected_helices
        make_directory(split_dir)

    def loop_to_delete(self, dssp: str):
        '''
        Residue numbers (pdb numbering) of the loop to delete, or np.nan if the
        design does not have the expected helices.
        '''
        # DSSP positions are 0-indexed: positions < new_res_length are the new residues
        loop = find_loop_to_delete(dssp, min_helix_length=self.min_helix_length,
                                   stop_at_res=self.new_res_length - 1, expected_helices=self.expected_helices)

        if not isinstance(loop, list) or len(loop) == 0:
            return np.nan

        return [x + 1 for x in loop]

    def split(self, df: pd.DataFrame) -> pd.DataFrame:
        '''
        Split every design in df (uses the dssp and cleaned_ligand_pdb columns).

        returns the designs that could be split, with the added columns
        deleted_loop and split_pdb
        '''
        df = df.copy()

        loops = []
        split_pdbs = []

        for dssp, pdb_path in tqdm(zip(df['dssp'], df['cleaned_ligand_pdb']), total=len(df)):
            loop = self.loop_to_delete(dssp)
            loops.append(loop)

            if not isinstance(loop, list):
                split_pdbs.append(np.nan)
                continue

            split_pdb_path = os.path.join(self.split_dir,
                                          os.path.basename(pdb_path).replace('_cleaned_ligand.pdb', '_split.pdb'))
            split_pdbs.append(split_protein_on_loop(pdb_path, loop, split_pdb_path))

        df['deleted_loop'] = loops
        df['split_pdb'] = split_pdbs

        df = df.dropna(subset=['split_pdb']).reset_index(drop=True)

        print(f'{len(df)} backbones were successfully split into 1 + 5 helical bundles\n')

        return df


def save_backbones(df: pd.DataFrame, save_dir: str):
    '''
    Copy the design (pdb + trb), cleaned and split pdbs of every row in df from
    scratch to save_dir/{backbones,cleaned,split}.
    '''
    print(f'Saving {len(df)} filtered backbones to: {save_dir}')

    for diffusion_path, cleaned_path, split_path in zip(df['diffusion_path'], df['cleaned_pdb'], df['split_pdb']):
        save_from_scratch(diffusion_path, os.path.join(save_dir, 'backbones'))
        save_from_scratch(diffusion_path.replace('.pdb', '.trb'), os.path.join(save_dir, 'backbones'))
        save_from_scratch(cleaned_path, os.path.join(save_dir, 'cleaned'))
        save_from_scratch(split_path, os.path.join(save_dir, 'split'))
