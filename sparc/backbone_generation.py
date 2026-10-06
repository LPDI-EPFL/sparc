'''
Step 01 - backbone generation.

1. LigandIsomerizer: isomerise the retinal of every input structure in silico
   (11-cis -> all-trans), producing the inputs for RFdiffusionAA.
2. DiffusionSweep: build the RFdiffusionAA commands for a grid of settings
   (diffusion steps x gates x potentials x sequence inpainting) and write
   them to a task file + slurm array script.

In all runs a new helix (the future 6th helix / binder) is diffused on the
N-terminus of the 5 helical bundle, while helix 1 and helix 5 are diffused to
resolve the clash with the isomerised retinal. RFdiffusionAA cannot take
several protein chains, so the new helix is generated as an extension of the
protein and split off into its own chain after scoring (step 02).
'''

import itertools
import os
from dataclasses import dataclass, field
from typing import Optional, Sequence

import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from sparc.config import PipelineConfig
from sparc.slurm import SlurmJob, write_task_file
from utils.analysis import get_protein_len
from utils.common import find_files, make_directory
from utils.rf_diffusion_utils import create_rfd_aa_command, isomerize


# =============================================================================
# Isomerisation
# =============================================================================

class LigandIsomerizer:
    '''
    Replace the ligand of each input pdb by an ideal conformer (e.g. all-trans
    retinal), aligned on a few atoms that should not move.

    ideal_ligand - mol2 file of the target conformer
    ligand_name - residue name of the ligand in the pdb files
    atoms_to_align - ligand atom names used for the alignment (around the
                     Schiff base for retinal)
    remove_covalent - remove ligand-protein bonds (the Schiff base)
    '''

    LOG_COLUMNS = ['input_pdb', 'output_pdb', 'alignment_rmsd', 'ligand_rmsd_isomerized',
                   'prot_ligand_clashes', 'protein_length']

    def __init__(self, ideal_ligand: str, ligand_name: str,
                 atoms_to_align: Sequence[str] = ('C13', 'C14', 'C15', 'C20'),
                 remove_covalent: bool = True):
        self.ideal_ligand = ideal_ligand
        self.ligand_name = ligand_name
        self.atoms_to_align = list(atoms_to_align)
        self.remove_covalent = remove_covalent

    @staticmethod
    def output_name(pdb_file: str) -> str:
        '''input.pdb -> input_isomerized.pdb'''
        root, ext = os.path.splitext(os.path.basename(pdb_file))
        return f'{root}_isomerized{ext}'

    def isomerize_file(self, pdb_file: str, output_dir: str) -> dict:
        '''Isomerise one pdb, write it to output_dir and return its log record.'''

        prot_len = get_protein_len(pdb_file)

        isomerized_mol, align_rmsd, full_ligand_rmsd, prot_ligand_clashes = isomerize(
            mol2_file=self.ideal_ligand,
            pdb_file=pdb_file,
            ligand=self.ligand_name,
            atoms_to_align=self.atoms_to_align,
            remove_covalent=self.remove_covalent,
            verbose=False
        )

        output_pdb = os.path.join(output_dir, self.output_name(pdb_file))

        writer = Chem.PDBWriter(output_pdb)
        writer.write(isomerized_mol)
        writer.close()

        return dict(zip(self.LOG_COLUMNS,
                        [pdb_file, output_pdb, align_rmsd, full_ligand_rmsd, prot_ligand_clashes, prot_len]))

    def run(self, input_dir: str, output_dir: str, log_csv: str) -> pd.DataFrame:
        '''Isomerise every pdb in input_dir. Writes and returns the log dataframe.'''

        files = find_files(input_dir, '*.pdb')
        if not files:
            raise FileNotFoundError(f'No pdb files found in {input_dir}')

        make_directory(output_dir)

        records = [self.isomerize_file(file, output_dir) for file in tqdm(files)]

        df = pd.DataFrame(records, columns=self.LOG_COLUMNS)
        df.to_csv(log_csv)

        print('Isomerized', len(df), 'input file(s). See', log_csv, 'for details')

        return df


# =============================================================================
# RFdiffusionAA sweep
# =============================================================================

@dataclass
class DiffusionSweep:
    '''
    Grid of RFdiffusionAA settings. One task (= one RFdiffusionAA run of
    n_designs designs) is written for every combination of
    input x diffuser_T x gate x potential x inpaint_seq x guide_decay.

    gates - list of [a, b, c]: residues 1-a (helix 1) and b+1-c (helix 5) are
            diffused, a+1-b and c+1-end are kept fixed. If a equals the protein
            length, the full input is used as the contig (partial diffusion).
    added_helix - length of the new N-terminal helix
    diffuser_Ts - number of diffusion steps
    n_designs - designs per task
    use_partial_diffusion - use diffuser.partial_T (not possible when adding residues)
    potentials, guide_decays, guide_scale - guiding potentials ([None] for none)
    inpaint_seq - for each value, whether to mask the sequence of the whole input
    chain - chain of the input protein
    '''

    gates: list = field(default_factory=lambda: [[28, 109, 142], [30, 110, 143], [32, 111, 144], [34, 112, 145]])
    added_helix: int = 33
    diffuser_Ts: list = field(default_factory=lambda: [60, 70, 80, 90, 100])
    n_designs: int = 2
    use_partial_diffusion: bool = False
    potentials: list = field(default_factory=lambda: [None])
    guide_scale: float = 1
    guide_decays: list = field(default_factory=lambda: [None])
    inpaint_seq: list = field(default_factory=lambda: [False, True])
    chain: str = 'A'

    LOG_COLUMNS = ['input_pdb', 'gate', 'ligand', 'diffuser_T', 'partial_diffusion', 'inpaint_seq', 'potential',
                   'guide_decay', 'guide_scale', 'contig', 'prefix', 'n_designs']

    def contig(self, gate: list, prot_len: int) -> str:
        '''RFdiffusionAA contig string for a gate and an input of length prot_len.'''
        if gate[0] == prot_len:
            return f'{prot_len}-{prot_len}'

        if not (0 < gate[0] < gate[1] < gate[2] < prot_len):
            raise ValueError(f'Invalid gate {gate} for a protein of length {prot_len}')

        chain = self.chain
        return (f'{self.added_helix},{gate[0]},{chain}{gate[0] + 1}-{gate[1]},'
                f'{gate[2] - gate[1]},{chain}{gate[2] + 1}-{prot_len}')

    def inpaint_contig(self, prot_len: int) -> str:
        '''Contig of the residues whose sequence is masked when inpainting.'''
        return f'{self.added_helix},{self.chain}1-{prot_len}'

    def combinations(self, files: list) -> list:
        return list(itertools.product(files, self.diffuser_Ts, self.gates, self.potentials,
                                      self.inpaint_seq, self.guide_decays))

    def build_tasks(self, isomerize_log: pd.DataFrame, input_dir: str, rfd_aa_dir: str, ligand_name: str,
                    working_dir: str) -> pd.DataFrame:
        '''
        Build the commands for every combination of settings.

        isomerize_log - dataframe from LigandIsomerizer.run (gives the protein lengths)
        input_dir - directory of isomerised inputs
        working_dir - where RFdiffusionAA writes the designs

        returns the log dataframe (LOG_COLUMNS + 'command')
        '''
        files = find_files(input_dir, '*.pdb')
        if not files:
            raise FileNotFoundError(f'No isomerized inputs found in {input_dir}')

        lengths = dict(zip(isomerize_log['output_pdb'], isomerize_log['protein_length']))

        records = []

        for run, (input_file, diffuser_T, gate, potential, inpainting, guide_decay) in \
                enumerate(tqdm(self.combinations(files))):

            # protein length from the isomerisation log (or computed if not logged)
            prot_len = int(lengths[input_file]) if input_file in lengths else get_protein_len(input_file)

            contig = self.contig(gate, prot_len)
            prefix = os.path.join(working_dir, "_".join([os.path.basename(input_file).split('.')[0],
                                                          str(run).zfill(3)]))
            inpaint = self.inpaint_contig(prot_len) if inpainting else None

            command = create_rfd_aa_command(
                input_pdb=input_file,
                contig=contig,
                partial_diffusion=self.use_partial_diffusion,
                diffuser_T=diffuser_T,
                rfd_aa_dir=rfd_aa_dir,
                out_prefix=prefix,
                ligand_name=ligand_name,
                num_designs=self.n_designs,
                guide_scale=self.guide_scale,
                guide_decay=guide_decay,
                hydra_run_dir=working_dir,
                potential=potential,
                startnum=0,
                inpaint_seq=inpaint
            )

            records.append(dict(zip(self.LOG_COLUMNS + ['command'],
                                    [input_file, gate, ligand_name, diffuser_T, self.use_partial_diffusion,
                                     inpainting, potential, guide_decay, self.guide_scale, contig, prefix,
                                     self.n_designs, command])))

        return pd.DataFrame(records, columns=self.LOG_COLUMNS + ['command'])

    def run(self, config: PipelineConfig, isomerize_log: Optional[pd.DataFrame] = None,
            slurm_job: Optional[SlurmJob] = None, group_size: int = 1) -> pd.DataFrame:
        '''
        Write the RFdiffusionAA task file, its slurm array script and the log.

        isomerize_log - defaults to reading paths.isomerize_log
        slurm_job - resources of the array job (defaults to rfd_aa_job(config))

        returns the log dataframe
        '''
        paths = config.paths
        paths.make_dirs('rfd_working_dir', 'rfd_output_dir', 'logging_dir')

        if isomerize_log is None:
            isomerize_log = pd.read_csv(paths.isomerize_log, index_col=0)

        df = self.build_tasks(isomerize_log, paths.isomerized_dir, config.tools.rfd_aa_dir,
                              config.ligand_name, paths.rfd_working_dir)

        n_tasks = write_task_file(paths.rfd_tasks, df['command'].tolist())

        slurm_job = slurm_job or rfd_aa_job(config)
        slurm_job.write_array_script(paths.rfd_script, paths.rfd_tasks, n_tasks, chdir=paths.logging_dir,
                                     group_size=group_size)

        df[self.LOG_COLUMNS].to_csv(paths.diffusion_log)

        print('wrote', n_tasks, 'tasks to', paths.rfd_tasks)
        print('this will generate', n_tasks * self.n_designs, 'backbones in', paths.rfd_working_dir)
        print('see', paths.diffusion_log, 'for details')

        return df


def rfd_aa_job(config: PipelineConfig, **kwargs) -> SlurmJob:
    '''Default slurm resources for RFdiffusionAA (one L40S GPU, 30 min per task).'''
    settings = dict(name='rfd_aa', conda_env=config.tools.conda_env_rfd_aa, conda_sh=config.tools.conda_sh,
                    partition='l40s', gpus=1, cpus=8, mem='12gb', time='0:30:00')
    settings.update(kwargs)
    return SlurmJob(**settings)
