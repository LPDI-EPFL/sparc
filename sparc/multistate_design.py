'''
Step 03 - multistate sequence design with LigandMPNN.

A single sequence is designed for both conformations of each design:

    inactive state - the starting 5 helical bundle (monomer, 11-cis retinal)
    active state   - the RFdiffusionAA backbone (5 helical bundle + 6th helix,
                     all-trans retinal)

The two states are written into one 'multistate' pdb (inactive bundle = chain A,
active bundle = chain B, 6th helix = chain C) and the bundle positions of
chains A and B are tied, as if designing a homodimer.

1. ReferenceBundle: per starting structure - sequence, retinal contacts,
   essential residues (Lys, Glu counterion and their Tyr/Ser partners).
2. MultistateInputBuilder: trim the active bundle to the reference length,
   thread the reference sequence onto it and write the multistate pdb.
3. DesignPositionSelector: choose the designed positions - residues whose
   local environment changes between the states (CA lDDT) plus the retinal
   pocket, minus the essential residues.
4. LigandMPNNJobWriter: split the designs into batches and write the json
   inputs, the task file and the slurm array script for the modified LigandMPNN.

Note: the LigandMPNN run.py used here (see ToolPaths.ligand_mpnn_dir) has been
modified to take per-pdb symmetry residues / weights (--symmetry_*_multi) and to
read the fixed residues correctly. Check the fixed / designed positions of the
outputs!
'''

import json
import os
import random
import shutil
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq3
from tqdm import tqdm

from sparc.config import PipelineConfig
from sparc.slurm import SlurmJob
from utils.analysis import per_residue_ca_lddt
from utils.biopdb_utils import find_hbond_partners, find_ligand_contacts, get_ca_atoms, get_sequence, \
    write_multistate_pdb
from utils.common import find_files, make_directory, parse_literal

# chain layout of the multistate pdb written by MultistateInputBuilder
EXPECTED_CHAIN_MAPPING = {'A': ['A', 'B'], 'B': ['C']}


# =============================================================================
# Reference (starting) structures
# =============================================================================

@dataclass
class ReferenceBundle:
    '''
    Information about one starting 5 helical bundle.

    sequence - {chain: [one letter codes]}
    ligand_contacts - residues within 4.5 A of the ligand
    hbond_partners - Tyr / Ser residues with OH / OG within 5 A of the Lys NZ
    essential_res - never designed: Lys, Glu and the hbond partners
    '''

    id: str
    reference_path: str
    reference_sequence: dict
    ligand_contacts: list
    k_index: int
    e_index: int
    hbond_partners: list
    essential_res: list

    @classmethod
    def from_pdb(cls, pdb_path: str, ligand_name: str, k_index: int, e_index: int,
                 chain: str = 'A') -> 'ReferenceBundle':
        model = PDBParser(QUIET=True).get_structure('pdb', pdb_path)[0]

        if k_index not in model[chain] or e_index not in model[chain]:
            raise KeyError(f'Residue {k_index} or {e_index} not found in chain {chain} of {pdb_path}')

        lys = model[chain][k_index]
        if lys.get_resname() != 'LYS':
            print(f'Warning: residue {k_index} of {pdb_path} is {lys.get_resname()}, not LYS')

        hbond_partners = find_hbond_partners(model, [lys['NZ']])[1]

        return cls(
            id=os.path.basename(pdb_path).replace('.pdb', ''),
            reference_path=pdb_path,
            reference_sequence=get_sequence(model),
            ligand_contacts=find_ligand_contacts(model, ligand_name=ligand_name),
            k_index=k_index,
            e_index=e_index,
            hbond_partners=hbond_partners,
            essential_res=sorted(hbond_partners + [k_index, e_index]),
        )

    @staticmethod
    def load_all(reference_dir: str, ligand_name: str, k_index: int, e_index: int,
                 log_csv: Optional[str] = None) -> pd.DataFrame:
        '''Parse every pdb in reference_dir. Returns (and optionally saves) a dataframe.'''
        pdbs = find_files(reference_dir, '*.pdb')
        print(f'Found {len(pdbs)} PDB files in {reference_dir}')

        df = pd.DataFrame([asdict(ReferenceBundle.from_pdb(pdb, ligand_name, k_index, e_index)) for pdb in pdbs])

        if log_csv:
            df.to_csv(log_csv)
            print(f'Saved {len(df)} reference PDB records to {log_csv}')

        return df


def reference_id_from_design(diffusion_path: str, split_on: str = '_isomerized_') -> str:
    '''<ref>_isomerized_<run>_<n>.pdb -> <ref>'''
    return os.path.basename(diffusion_path).split(split_on, 1)[0]


# =============================================================================
# Multistate pdbs
# =============================================================================

class MultistateInputBuilder:
    '''
    Prepare the active state backbone and write the multistate pdb.

    For each design:
      - trim chain A (the bundle) at the N-terminus to the reference length
        (the split backbone may keep some of the added residues)
      - thread the reference sequence onto chain A (RFdiffusionAA changes it)
      - save the processed pdb, and a chain A only 'monomer' version
      - write the multistate pdb [reference, processed]
    '''

    def __init__(self, pre_process_dir: str, multistate_pdbs_dir: str):
        self.pre_process_dir = pre_process_dir
        self.multistate_pdbs_dir = multistate_pdbs_dir
        self._parser = PDBParser(QUIET=True)
        self._pdb_io = PDBIO()
        make_directory(pre_process_dir)
        make_directory(multistate_pdbs_dir)

    def build(self, split_pdb: str, reference_path: str, reference_sequence: dict) -> dict:
        '''Process one design. Returns the new columns for the design.'''

        name = os.path.basename(split_pdb).replace('_split.pdb', '')

        sample = self._parser.get_structure('sample', split_pdb)[0]
        unprocessed_sequence = get_sequence(sample)

        hb_6_sequence = ''.join(unprocessed_sequence['A'])
        hb_5_sequence = ''.join(reference_sequence['A'])

        new_length = len(hb_6_sequence)
        reference_length = len(hb_5_sequence)

        if new_length < reference_length:
            raise ValueError(f'The new bundle {split_pdb} is shorter than the reference: '
                             f'{new_length} < {reference_length}')

        chain_a = sample['A']

        # trim the extra N-terminal residues, then renumber from 1
        if new_length > reference_length:
            for res_id in range(1, new_length - reference_length + 1):
                chain_a.detach_child((' ', res_id, ' '))

            for i, residue in enumerate(list(chain_a), start=1):
                residue.id = (residue.id[0], i, residue.id[2])

        # thread the reference sequence onto the sample
        sample_res = [res for res in chain_a.get_residues() if is_aa(res)]

        if len(sample_res) != reference_length:
            raise ValueError(f'Processing failed for {split_pdb}: the lengths still do not match '
                             f'({len(sample_res)} != {reference_length})')

        for residue, one_letter in zip(sample_res, reference_sequence['A']):
            residue.resname = seq3(one_letter).upper()

        processed_pdb = os.path.join(self.pre_process_dir, f'{name}_processed.pdb')
        self._pdb_io.set_structure(sample)
        self._pdb_io.save(processed_pdb)

        monomer_pdb = processed_pdb.replace('.', '_monomer.')
        self._pdb_io.set_structure(chain_a)
        self._pdb_io.save(monomer_pdb)

        multistate_pdb = os.path.join(self.multistate_pdbs_dir, f'{name}_multistate.pdb')
        chain_mapping = write_multistate_pdb([reference_path, processed_pdb], multistate_pdb)

        if chain_mapping != EXPECTED_CHAIN_MAPPING:
            raise ValueError(f'Unexpected chains in {multistate_pdb}: {chain_mapping} '
                             f'(expected {EXPECTED_CHAIN_MAPPING})')

        return {'hb_6_processed': processed_pdb,
                'hb_6_unprocessed_sequence': unprocessed_sequence,
                'hb_6_monomer': monomer_pdb,
                'multistate_pdb': multistate_pdb}

    def build_all(self, df: pd.DataFrame, split_dir: str) -> pd.DataFrame:
        '''
        Process every design of df (needs split_pdb, reference_path and
        reference_sequence). The split pdbs are read from split_dir.
        '''
        records = []
        for split_pdb, reference_path, reference_sequence in tqdm(
                zip(df['split_pdb'], df['reference_path'], df['reference_sequence']), total=len(df)):
            records.append(self.build(os.path.join(split_dir, os.path.basename(split_pdb)),
                                      reference_path, parse_literal(reference_sequence)))

        return pd.concat([df.reset_index(drop=True), pd.DataFrame(records)], axis=1)


# =============================================================================
# Designed positions
# =============================================================================

@dataclass
class DesignPositionSelector:
    '''
    Select the positions to design for each design.

    designed = (CA lDDT between the states < lddt_cutoff) + ligand contacts
               - essential residues
    biased   = designed positions that contact the ligand (in the reference)
    fixed    = everything else

    lddt_cutoff - residues with a per residue CA lDDT below this are designed
    lddt_radius - inclusion radius of the lDDT calculation
    '''

    lddt_cutoff: float = 0.95
    lddt_radius: float = 10

    def select(self, reference_path: str, monomer_path: str, ligand_contacts: list, essential_res: list,
               reference_length: int) -> dict:

        ref_ca = np.array([atom.get_coord() for atom in get_ca_atoms(reference_path)])
        smpl_ca = np.array([atom.get_coord() for atom in get_ca_atoms(monomer_path)])

        if ref_ca.shape != smpl_ca.shape:
            raise ValueError(f'CA atoms do not match between {reference_path} and {monomer_path}: '
                             f'{ref_ca.shape} != {smpl_ca.shape}')

        lddt_arr = per_residue_ca_lddt(ref_ca, smpl_ca, cutoff=self.lddt_radius)

        # residues that change environment (1-indexed), plus the retinal pocket
        design_pos = {i + 1 for i, score in enumerate(lddt_arr) if score < self.lddt_cutoff}
        design_pos |= set(ligand_contacts)

        # never design the essential residues
        design_pos = sorted(design_pos - set(essential_res))

        res_to_bias = [x for x in design_pos if x in set(ligand_contacts)]

        fixed_residues = sorted(set(range(1, reference_length + 1)) - set(design_pos))

        return {'fixed_pos': fixed_residues, 'tied_pos': design_pos, 'residues_to_bias': res_to_bias}

    def select_all(self, df: pd.DataFrame, n_inspect: int = 10, seed: Optional[int] = None) -> pd.DataFrame:
        '''Add fixed_pos, tied_pos and residues_to_bias columns to df. Prints n_inspect random examples.'''

        rng = random.Random(seed)
        inspect = set(rng.sample(range(len(df)), k=min(n_inspect, len(df))))

        records = []
        for i, row in enumerate(tqdm(df.itertuples(index=False), total=len(df))):
            reference_sequence = parse_literal(row.reference_sequence)
            selection = self.select(row.reference_path, row.hb_6_monomer, parse_literal(row.ligand_contacts),
                                    parse_literal(row.essential_res), len(reference_sequence['A']))
            records.append(selection)

            if i in inspect:
                print(f"Selected {len(selection['tied_pos'])} residues for design")
                print(f'Model: {row.hb_6_processed}')
                print('sele resi', '+'.join(str(x) for x in selection['tied_pos']))
                print(f"Fixing residues: {selection['fixed_pos']}")
                print(f"Designing residues: {selection['tied_pos']}")
                print(f"Biasing residues: {selection['residues_to_bias']}")
                print('')

        return pd.concat([df.reset_index(drop=True), pd.DataFrame(records)], axis=1)


# =============================================================================
# LigandMPNN inputs
# =============================================================================

@dataclass
class LigandMPNNSettings:
    '''Model and sampling settings of a LigandMPNN run.'''

    model_type: str = 'ligand_mpnn'
    checkpoint: str = 'model_params/ligandmpnn_v_32_030_25.pt'  # relative to the LigandMPNN directory
    temperature: float = 0.25
    batch_size: int = 10
    number_of_batches: int = 60



@dataclass
class LigandMPNNJobWriter:
    '''
    Write the LigandMPNN multistate inputs in num_jobs batches.

    Per batch, json files mapping each multistate pdb to:
        pdb_paths_<i>.jsonl         - {pdb: name}
        fixed_pos_<i>.jsonl         - {pdb: 'A1 A2 ... B1 B2 ...'} (fixed in both bundle states)
        omit_AAs_<i>.jsonl          - {pdb: {'A12': 'CDEHKR', ...}} per residue omitted amino acids
        symmetry_res_<i>.jsonl      - {pdb: 'A5,B5|A9,B9|...'} tied positions
        symmetry_weights_<i>.jsonl  - {pdb: '0.5,0.5|0.5,0.5|...'}

    bundle_chains - chains of the inactive and active bundle in the multistate pdb
    helix_chain - chain of the 6th helix (designed in the active state only)
    res_to_omit - omitted at the biased (retinal contacting) positions
    global_omit - omitted at every other position
    tied_weights - weights of the (inactive, active) states for tied positions
    '''

    num_jobs: int = 20
    bundle_chains: tuple = ('A', 'B')
    helix_chain: str = 'C'
    res_to_omit: str = 'CDEHKR'
    global_omit: str = 'C'
    tied_weights: tuple = (0.5, 0.5)
    settings: LigandMPNNSettings = field(default_factory=LigandMPNNSettings)

    def fixed_string(self, fixed_pos: list) -> str:
        return ' '.join(' '.join(f'{chain}{x}' for x in fixed_pos) for chain in self.bundle_chains)

    def omit_dict(self, residues_to_bias: list, bundle_length: int, helix_length: int) -> dict:
        biased = set(residues_to_bias)
        omit = {}
        for chain in self.bundle_chains:
            for x in range(1, bundle_length + 1):
                omit[f'{chain}{x}'] = self.res_to_omit if x in biased else self.global_omit
        for x in range(1, helix_length + 1):
            omit[f'{self.helix_chain}{x}'] = self.global_omit
        return omit

    def symmetry_strings(self, tied_pos: list) -> tuple:
        tied = '|'.join(','.join(f'{chain}{pos}' for chain in self.bundle_chains) for pos in sorted(tied_pos))
        weights = '|'.join(','.join(str(w) for w in self.tied_weights) for _ in tied_pos)
        return tied, weights

    def json_inputs(self, df: pd.DataFrame, pdb_column: str = 'multistate_pdb') -> dict:
        '''The five json dictionaries for the designs in df.'''
        out = {'pdb_paths': {}, 'fixed_pos': {}, 'omit_AAs': {}, 'symmetry_res': {}, 'symmetry_weights': {}}

        for row in df.itertuples(index=False):
            pdb = getattr(row, pdb_column)
            bundle_length = len(parse_literal(row.reference_sequence)['A'])
            helix_length = len(parse_literal(row.hb_6_unprocessed_sequence)['B'])

            out['pdb_paths'][pdb] = os.path.basename(pdb).replace('.pdb', '')
            out['fixed_pos'][pdb] = self.fixed_string(parse_literal(row.fixed_pos))
            out['omit_AAs'][pdb] = self.omit_dict(parse_literal(row.residues_to_bias), bundle_length, helix_length)
            out['symmetry_res'][pdb], out['symmetry_weights'][pdb] = \
                self.symmetry_strings(parse_literal(row.tied_pos))

        return out

    def command(self, jsons_dir: str, batch: int, ligand_mpnn_dir: str, out_folder: str) -> str:
        s = self.settings
        checkpoint = os.path.join(ligand_mpnn_dir, s.checkpoint)
        return (f'python {os.path.join(ligand_mpnn_dir, "run.py")} '
                f'--pdb_path_multi {jsons_dir}/pdb_paths_{batch}.jsonl '
                f'--fixed_residues_multi {jsons_dir}/fixed_pos_{batch}.jsonl '
                f'--omit_AA_per_residue_multi {jsons_dir}/omit_AAs_{batch}.jsonl '
                f'--symmetry_residues_multi {jsons_dir}/symmetry_res_{batch}.jsonl '
                f'--symmetry_weights_multi {jsons_dir}/symmetry_weights_{batch}.jsonl '
                f'--model_type {s.model_type} '
                f'--checkpoint_{s.model_type} {checkpoint} '
                f'--out_folder {out_folder} '
                f'--temperature {s.temperature} '
                f'--batch_size {s.batch_size} '
                f'--number_of_batches {s.number_of_batches}')

    def write(self, df: pd.DataFrame, multistate_pdbs_dir: str, jsons_dir: str, out_folder: str,
              ligand_mpnn_dir: str) -> tuple:
        '''
        Move the multistate pdbs into batch_<i> sub directories, write the json
        inputs per batch and return (df with mpnn_batch / multistate_pdb_new
        columns, list of commands).

        The number of batches is capped at the number of designs.
        '''
        make_directory(jsons_dir)

        n_jobs = max(1, min(self.num_jobs, len(df)))
        df = df.reset_index(drop=True).copy()
        df['mpnn_batch'] = -1
        df['multistate_pdb_new'] = ''

        commands = []

        for batch, indices in enumerate(np.array_split(np.arange(len(df)), n_jobs)):
            batch_dir = os.path.join(multistate_pdbs_dir, f'batch_{batch}')
            make_directory(batch_dir)

            for i in indices:
                source = df.at[i, 'multistate_pdb']
                destination = os.path.join(batch_dir, os.path.basename(source))
                if os.path.abspath(source) != os.path.abspath(destination):
                    shutil.move(source, destination)
                df.at[i, 'mpnn_batch'] = batch
                df.at[i, 'multistate_pdb_new'] = destination

            for name, content in self.json_inputs(df.loc[indices], 'multistate_pdb_new').items():
                with open(os.path.join(jsons_dir, f'{name}_{batch}.jsonl'), 'w') as f:
                    f.write(json.dumps(content) + '\n')

            commands.append(self.command(jsons_dir, batch, ligand_mpnn_dir, out_folder))

        print(f'Wrote LigandMPNN inputs for {len(df)} designs in {n_jobs} batches to {jsons_dir}')

        return df, commands


def mpnn_job(config: PipelineConfig, **kwargs) -> SlurmJob:
    '''Default slurm resources for LigandMPNN (kuma has GPU partitions only).'''
    settings = dict(name='msmpnn', conda_env=config.tools.conda_env_design, conda_sh=config.tools.conda_sh,
                    partition='l40s', gpus=1, cpus=8, mem='32gb', time='24:00:00')
    settings.update(kwargs)
    return SlurmJob(**settings)
