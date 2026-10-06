'''
Steps 05 / 06 - AlphaFold3 prediction and analysis of the AF2-filtered designs.

Step 05 - AF3InputBuilder: write one AF3 json per design and state
    monomer - bundle (chain A) + retinal (chain B)
    complex - bundle (chain A) + retinal (chain B) + 6th helix (chain C)
The retinal is a user CCD ligand (RET-cis, input/RET-cis_ccd.cif) covalently
bonded to the Schiff base lysine (NZ - C15). The jsons are split into several
input directories (one AF3 job each), and a task file + slurm array script are
written.

Step 06 - AF3StateAnalyzer: measure, for both states,
    monomer: CA RMSD to the starting structure, Lys NZ - Glu OE1/OE2
             distances, Tyr/Ser H-bond partners of the Glu, retinal RMSD to an
             11-cis template, retinal bend angle and radius of gyration
    complex: retinal RMSD to an all-trans template, bend angle, radius of gyration
AF3 cannot fix the ligand conformation, so these measurements are used to find
the predictions with the correct isomer in each state (AF3Filter).
'''

import glob
import json
import math
import os
import shutil
import statistics
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer
from Bio.PDB.vectors import calc_angle
from tqdm import tqdm

from sparc.config import PipelineConfig
from sparc.slurm import SlurmJob, write_task_file
from utils.alphafold3_utils import create_af3_command, distribute_files
from utils.analysis import compute_rog
from utils.biopdb_utils import find_hbond_partners, get_ca_atoms, get_ligand_atoms, load_model
from utils.common import get_reference_pdb, make_directory


# =============================================================================
# Step 05 - inputs
# =============================================================================

class AF3InputBuilder:
    '''
    Build AF3 json inputs (single sequence mode, no MSA / templates).

    ccd_path - user CCD (mmCIF) definition of the ligand
    ccd_code - ligand code used in the json (must match the CCD)
    lys_index - residue of chain A bonded to the ligand
    lys_atom, ligand_atom - the bonded atoms
    model_seeds - AF3 model seeds
    '''

    def __init__(self, ccd_path: str, lys_index: int, ccd_code: str = 'RET-cis', lys_atom: str = 'NZ',
                 ligand_atom: str = 'C15', model_seeds=(1,)):
        with open(ccd_path, 'r') as f:
            self.ccd = f.read()
        self.ccd_code = ccd_code
        self.lys_index = int(lys_index)
        self.lys_atom = lys_atom
        self.ligand_atom = ligand_atom
        self.model_seeds = list(model_seeds)

    @staticmethod
    def protein(chain: str, sequence: str) -> dict:
        return {"protein": {"id": [chain], "sequence": sequence, "unpairedMsa": "", "pairedMsa": "",
                            "templates": []}}

    def ligand(self, chain: str = 'B') -> dict:
        return {"ligand": {"id": [chain], "ccdCodes": [self.ccd_code]}}

    def build(self, name: str, sequence: str, helix_sequence: Optional[str] = None) -> dict:
        '''json for the monomer (helix_sequence None) or the complex.'''
        sequences = [self.protein('A', sequence), self.ligand('B')]
        if helix_sequence is not None:
            sequences.append(self.protein('C', helix_sequence))

        return {
            "name": name,
            "sequences": sequences,
            "bondedAtomPairs": [
                [['A', self.lys_index, self.lys_atom], ["B", 1, self.ligand_atom]]
            ],
            "userCCD": self.ccd,
            "modelSeeds": self.model_seeds,
            "dialect": "alphafold3",
            "version": 1
        }

    def write_inputs(self, df: pd.DataFrame, monomer_dir: str, complex_dir: str) -> int:
        '''
        Write the monomer and complex json of every design in df
        (columns id, sequence_hb_5, sequence_sixth_helix). Returns the number of designs.
        '''
        make_directory(monomer_dir)
        make_directory(complex_dir)

        for name, sequence, helix_sequence in tqdm(zip(df['id'], df['sequence_hb_5'], df['sequence_sixth_helix']),
                                                   total=len(df)):
            for directory, job in [(monomer_dir, self.build(name, sequence)),
                                   (complex_dir, self.build(name, sequence, helix_sequence))]:
                with open(os.path.join(directory, f'{name}.json'), 'w') as fobj:
                    json.dump(job, fobj)

        print(f'Finished creating {len(df)} monomer and complex json files')
        return len(df)


def af3_job(config: PipelineConfig, **kwargs) -> SlurmJob:
    '''Default slurm resources for AF3 (one L40S GPU per input directory).'''
    settings = dict(name='af3', conda_env=config.tools.conda_env_af3, conda_sh=config.tools.conda_sh,
                    partition='l40s', gpus=1, cpus=8, mem='32gb', time='48:00:00')
    settings.update(kwargs)
    return SlurmJob(**settings)


def run_af3_setup(config: PipelineConfig, af2_csv: Optional[str] = None, num_monomer_dirs: int = 20,
                  num_complex_dirs: int = 20, builder: Optional[AF3InputBuilder] = None,
                  slurm_job: Optional[SlurmJob] = None) -> list:
    '''
    Step 05: write the AF3 jsons for the designs of af2_csv (default: the AF2
    filtered scores), split them into input directories and write the task
    file and slurm array script. Returns the commands.
    '''
    paths = config.paths
    for name in ['af3_input_monomer_dir', 'af3_input_complex_dir', 'af3_output_monomer_dir',
                 'af3_output_complex_dir']:
        paths.make_dirs(name)

    df = pd.read_csv(af2_csv or paths.af2_scores_filtered)
    print(f'Preparing AF3 inputs for {len(df)} designs')

    builder = builder or AF3InputBuilder(paths.cis_retinal_ccd, config.lys_index)
    builder.write_inputs(df, paths.af3_input_monomer_dir, paths.af3_input_complex_dir)

    commands = []
    for input_dir, output_dir, n_dirs in [
            (paths.af3_input_monomer_dir, paths.af3_output_monomer_dir, num_monomer_dirs),
            (paths.af3_input_complex_dir, paths.af3_output_complex_dir, num_complex_dirs)]:
        # only the jsons at the top level are new; sub directories were distributed before
        jsons = glob.glob(os.path.join(input_dir, '*.json'))
        for sub_dir in distribute_files(jsons, input_dir, n_dirs):
            commands.append(create_af3_command(sub_dir, output_dir, af3_script=config.tools.af3_script,
                                               model_dir=config.tools.af3_model_dir, db_dir=config.tools.af3_db_dir))

    if not commands:
        print('No AF3 inputs to predict, no tasks written')
        return commands

    n_tasks = write_task_file(paths.af3_tasks, commands)
    (slurm_job or af3_job(config)).write_array_script(paths.af3_script, paths.af3_tasks, n_tasks,
                                                      chdir=paths.logging_dir)
    print(f'Wrote {n_tasks} AF3 tasks to {paths.af3_tasks}')

    return commands


# =============================================================================
# Step 06 - analysis
# =============================================================================

def retinal_bend_angle(ligand_residue_atoms: list, end_atoms=('C6', 'C15'), central_atoms=('C9', 'C10', 'C11')):
    '''
    Mean angle (radians) end_atom_1 - central atom - end_atom_2 over the central
    atoms: ~ 2.2 rad (125 deg) for 11-cis and ~ 2.9 rad (> 160 deg) for all-trans retinal.
    '''
    atoms = {atom.get_id(): atom for atom in ligand_residue_atoms}

    missing = [name for name in list(end_atoms) + list(central_atoms) if name not in atoms]
    if missing:
        raise KeyError(f'Ligand atoms {missing} not found')

    end_1, end_2 = (atoms[name].get_vector() for name in end_atoms)

    return statistics.mean(calc_angle(end_1, atoms[name].get_vector(), end_2) for name in central_atoms)


def ligand_rmsd_to_template(template_atoms: list, ligand_atoms: list, model) -> float:
    '''
    Superimpose the ligand on a template ligand (atoms matched by name) and
    return the all atom RMSD. The whole model is moved.
    '''
    template = {atom.get_id(): atom for atom in template_atoms}
    pairs = [(template[atom.get_id()], atom) for atom in ligand_atoms if atom.get_id() in template]

    if len(pairs) != len(ligand_atoms) or len(pairs) != len(template_atoms):
        raise ValueError(f'Ligand atoms do not match the template ({len(ligand_atoms)} ligand atoms, '
                         f'{len(template_atoms)} template atoms, {len(pairs)} matched)')

    super_imposer = Superimposer()
    super_imposer.set_atoms([p[0] for p in pairs], [p[1] for p in pairs])
    super_imposer.apply(model.get_atoms())
    return super_imposer.rms


def best_hbond_distance(hbond_partners: list, optimum_distance: float = 2.8) -> Tuple[bool, float]:
    '''
    From a list of {'Y72': distance} dictionaries, return (whether any partner
    was found, the distance closest to optimum_distance or -1).
    '''
    distances = [value for item in hbond_partners for value in item.values()]
    if not distances:
        return False, -1

    lst = np.asarray(distances)
    return True, float(lst[np.abs(lst - optimum_distance).argmin()])


class AF3StateAnalyzer:
    '''
    Measure the AF3 monomer (inactive, 11-cis) and complex (active, all-trans)
    predictions.

    reference_dir - starting structures (for the monomer CA RMSD)
    cis_template, trans_template - pdbs of the retinal in each conformation
    ligand_name - ligand residue name in the AF3 models
    template_ligand_name - ligand residue name in the templates
    lys_index, glu_index - Schiff base lysine and counterion glutamate (chain A)
    '''

    def __init__(self, reference_dir: str, cis_template: str, trans_template: str, lys_index: int, glu_index: int,
                 ligand_name: str = 'RET-cis', template_ligand_name: str = 'RET', optimum_hbond_distance: float = 2.8):
        self.reference_dir = reference_dir
        self.ligand_name = ligand_name
        self.lys_index = lys_index
        self.glu_index = glu_index
        self.optimum_hbond_distance = optimum_hbond_distance

        parser = PDBParser(QUIET=True)
        self.cis_template = get_ligand_atoms(parser.get_structure('cis', cis_template)[0], template_ligand_name)
        self.trans_template = get_ligand_atoms(parser.get_structure('trans', trans_template)[0], template_ligand_name)

        self._references = {}

    def _reference_ca(self, reference_path: str) -> list:
        if reference_path not in self._references:
            self._references[reference_path] = get_ca_atoms(load_model(reference_path, 'reference'), 'A')
            print(f'Loaded reference PDB {os.path.basename(reference_path)}')
        return self._references[reference_path]

    def _ligand_scores(self, model, template_atoms: list) -> dict:
        ligand_atoms = get_ligand_atoms(model, self.ligand_name)
        if not ligand_atoms:
            raise ValueError(f'Ligand {self.ligand_name} not found in the model')
        return {
            'rog': compute_rog(np.array([atom.get_coord() for atom in ligand_atoms]), min_dist=0),
            'angle': retinal_bend_angle(ligand_atoms),
            'rmsd': ligand_rmsd_to_template(template_atoms, ligand_atoms, model),
        }

    def analyse_monomer(self, af3_monomer_path: str) -> dict:
        reference_path = get_reference_pdb(af3_monomer_path, reference_dir=self.reference_dir,
                                           split_on='_isomerized_')
        reference_ca = self._reference_ca(reference_path)

        af3_model = load_model(af3_monomer_path, 'sample')
        sample_ca = get_ca_atoms(af3_model, 'A')

        # if the lengths differ, compare the C-terminal residues
        n = min(len(sample_ca), len(reference_ca))
        super_imposer = Superimposer()
        super_imposer.set_atoms(reference_ca[len(reference_ca) - n:], sample_ca[len(sample_ca) - n:])
        super_imposer.apply(af3_model.get_atoms())
        ca_rmsd = super_imposer.rms

        ligand = self._ligand_scores(af3_model, self.cis_template)

        chain = af3_model['A']
        lys_nz = chain[self.lys_index]['NZ']
        glu_oe1 = chain[self.glu_index]['OE1']
        glu_oe2 = chain[self.glu_index]['OE2']

        hbond_partners = find_hbond_partners(af3_model, [glu_oe1, glu_oe2])[0]
        hbond_bool, best_distance = best_hbond_distance(hbond_partners, self.optimum_hbond_distance)

        return {
            'k_e_dist_1': lys_nz - glu_oe1,
            'k_e_dist_2': lys_nz - glu_oe2,
            'ligand_rmsd_monomer': ligand['rmsd'],
            'ligand_angle_monomer': ligand['angle'],
            'ligand_angle_monomer_degrees': ligand['angle'] * 180 / math.pi,
            'ligand_rog_monomer': ligand['rog'],
            'structure_rmsd': ca_rmsd,
            'hbond_partners': hbond_partners,
            'hbond_bool': hbond_bool,
            'best_hbond_distance': best_distance,
        }

    def analyse_complex(self, af3_complex_path: str) -> dict:
        ligand = self._ligand_scores(load_model(af3_complex_path, 'af3'), self.trans_template)
        return {
            'ligand_rmsd_complex': ligand['rmsd'],
            'ligand_angle_complex': ligand['angle'],
            'ligand_angle_complex_degrees': ligand['angle'] * 180 / math.pi,
            'ligand_rog_complex': ligand['rog'],
        }

    def analyse(self, df: pd.DataFrame) -> pd.DataFrame:
        '''Add the monomer and complex measurements (columns path_monomer, path_complex) to df.'''
        records = []
        for monomer_path, complex_path in tqdm(zip(df['path_monomer'], df['path_complex']), total=len(df)):
            record = self.analyse_monomer(monomer_path)
            record.update(self.analyse_complex(complex_path))
            records.append(record)

        return pd.concat([df.reset_index(drop=True), pd.DataFrame(records)], axis=1)


def merge_af3_af2_scores(df_monomer: pd.DataFrame, df_complex: pd.DataFrame, af2_df: pd.DataFrame) -> pd.DataFrame:
    '''Merge the AF3 monomer, AF3 complex and AF2 scores on the design id.'''
    af3_df = df_monomer.merge(df_complex, on='id', suffixes=('_monomer', '_complex'), how='inner')
    af3_df = af3_df.sort_values(by=['id']).reset_index(drop=True)

    df = af3_df.merge(af2_df, on='id', suffixes=('_af3', '_af2'), how='inner')

    print(f'{len(df)} designs with AF3 monomer, AF3 complex and AF2 scores')
    return df


@dataclass
class AF3Filter:
    '''Thresholds on the AF3 (and AF2) scores. Ranges are inclusive.'''

    min_ligand_plddt_monomer: float = 70
    min_ligand_plddt_complex: float = 70
    max_best_hbond_distance: float = 3.2
    k_e_dist: Tuple[float, float] = (3.0, 4.3)
    min_plddt_monomer_af2: float = 0.7
    max_structure_rmsd: float = 2
    ligand_angle_monomer_degrees: Tuple[float, float] = (120, 135)
    min_ligand_angle_complex_degrees: float = 160

    def mask(self, df: pd.DataFrame) -> pd.Series:
        return ((df['mean_ligand_plddt_monomer'] > self.min_ligand_plddt_monomer)
                & (df['mean_ligand_plddt_complex'] > self.min_ligand_plddt_complex)
                & (df['best_hbond_distance'] < self.max_best_hbond_distance)
                & (df['k_e_dist_1'].between(*self.k_e_dist))
                & (df['k_e_dist_2'].between(*self.k_e_dist))
                & (df['plddt_monomer_af2'] > self.min_plddt_monomer_af2)
                & (df['structure_rmsd'] < self.max_structure_rmsd)
                & (df['ligand_angle_monomer_degrees'].between(*self.ligand_angle_monomer_degrees))
                & (df['ligand_angle_complex_degrees'] > self.min_ligand_angle_complex_degrees))

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        filtered = df[self.mask(df)].reset_index(drop=True)
        print(f'Created a filtered dataframe with {len(filtered)} sequences')
        return filtered


def save_af3_models(df: pd.DataFrame, output_dir: str) -> list:
    '''
    Copy the AF3 monomer and complex models of every design in df to
    output_dir, renamed <...>_multistate_mpnn_{monomer,complex}_<n>_model.cif.
    '''
    make_directory(output_dir)
    print(f'Saving {len(df) * 2} models to: {output_dir}')

    saved = []
    for path_monomer, path_complex in zip(df['path_monomer'], df['path_complex']):
        for path, state in [(path_monomer, 'monomer'), (path_complex, 'complex')]:
            new_path = os.path.join(output_dir, os.path.basename(path).replace(
                '_multistate_mpnn_', f'_multistate_mpnn_{state}_'))
            shutil.copyfile(path, new_path)
            saved.append(new_path)

    return saved


def plot_af3_scores(df: pd.DataFrame, output_png: Optional[str] = None):
    '''
    Density plots of the AF3 / AF2 confidence and the retinal geometry in both
    states (scatter plots if there are too few designs for a density).
    Saved to output_png if given.
    '''
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(2, 3, figsize=(11, 7), dpi=300)

    plots = [
        (ax[0, 0], 'mean_protein_plddt_monomer', 'mean_protein_plddt_complex', (50, 100), (50, 100)),
        (ax[0, 1], 'mean_ligand_plddt_monomer', 'mean_ligand_plddt_complex', (50, 100), (50, 100)),
        (ax[0, 2], 'plddt_complex_af2', 'mean_protein_plddt_complex', (0.5, 1), (50, 100)),
        (ax[1, 0], 'ligand_rmsd_monomer', 'ligand_rmsd_complex', None, None),
        (ax[1, 1], 'ligand_angle_monomer_degrees', 'ligand_rog_monomer', None, None),
        (ax[1, 2], 'ligand_angle_complex_degrees', 'ligand_rog_complex', None, None),
    ]

    for axis, x, y, xlim, ylim in plots:
        try:
            if len(df) < 3:
                raise ValueError('too few points for a density')
            sns.kdeplot(data=df, x=x, y=y, ax=axis, fill=True, levels=15, cmap="Blues")
        except Exception:
            axis.clear()
            sns.scatterplot(data=df, x=x, y=y, ax=axis)
        if xlim:
            axis.set_xlim(*xlim)
        if ylim:
            axis.set_ylim(*ylim)

    sns.despine()

    if output_png:
        plt.savefig(output_png)

    return fig
