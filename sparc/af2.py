'''
Step 04 - AlphaFold2 prediction of the multistate MPNN sequences (shared parts).

Every sequence is predicted twice with ColabDesign (single sequence mode):
    monomer - the 5 helical bundle alone (inactive state), compared to the
              starting structure
    complex - bundle + 6th helix (active state), compared to the processed
              RFdiffusionAA backbone

This module holds the light-weight parts (no jax import):
    MPNNFastaReader - parse the LigandMPNN output fasta files
    load_af2_scores - read and deduplicate the AF2 score csv
    AF2Filter       - thresholds on pLDDT / RMSD
    af2_job         - slurm resources of the prediction job

The prediction itself is in sparc/af2_prediction.py and is run with
utils/af2_from_multistate_mpnn.py (see submission_scripts/af2.sh).
'''

import os
from dataclasses import dataclass
from typing import List

import pandas as pd

from sparc.config import PipelineConfig
from sparc.slurm import SlurmJob


@dataclass
class MPNNSequence:
    '''
    One designed sequence of a multistate MPNN run.

    name - the input (multistate pdb) name
    number - the sample number in the fasta file
    chains - the designed sequence of each chain in the multistate pdb
             (inactive bundle, active bundle, 6th helix)
    '''

    name: str
    number: str
    chains: List[str]

    @property
    def seq_id(self) -> str:
        return f'{self.name}_mpnn_{self.number}'

    @property
    def bundle_sequence(self) -> str:
        '''sequence of the 5 helical bundle (the first chain)'''
        return self.chains[0]

    @property
    def helix_sequence(self) -> str:
        '''sequence of the 6th helix (the last chain)'''
        return self.chains[-1]


class MPNNFastaReader:
    '''
    Parse multistate LigandMPNN fasta files.

    The first record of a file is the input sequence; the following records are
    the designs, with headers '>name, id=3, T=..., ...' and the chains of the
    multistate pdb separated by ':'.
    '''

    def read(self, fasta: str) -> List[MPNNSequence]:
        with open(fasta, 'r') as f:
            lines = [line.rstrip('\n') for line in f if line.strip()]

        if len(lines) % 2 != 0:
            raise ValueError(f'{fasta} does not contain header / sequence pairs')

        name = lines[0].lstrip('>').split(', ')[0]

        sequences = []
        for i in range(2, len(lines), 2):
            number = lines[i].lstrip('>').split(', ')[1].split('id=')[-1]
            chains = lines[i + 1].strip().split(':')
            sequences.append(MPNNSequence(name=name, number=number, chains=chains))

        return sequences


def load_af2_scores(af2_csv: str) -> pd.DataFrame:
    '''
    Read the AF2 score csv, dropping sequences predicted twice and duplicate
    bundle sequences (same sequence from different MPNN jobs).
    '''
    df = pd.read_csv(af2_csv)

    df = df.drop_duplicates(subset='path_monomer_af2')
    num_predictions = len(df)

    # dropping on the sequence of the 5 helical bundle, not the 6th helix
    df = df.drop_duplicates(subset='sequence_hb_5').reset_index(drop=True)

    print(f'Found CSV with predictions for {len(df)} unique sequences')
    print(f'Dropped {num_predictions - len(df)} duplicate sequences')

    return df


@dataclass
class AF2Filter:
    '''Thresholds on the AF2 predictions (pLDDT on a 0-1 scale, RMSD in A).'''

    max_monomer_rmsd: float = 2
    max_complex_rmsd: float = 3.5
    min_plddt_monomer: float = 0.7
    min_plddt_complex: float = 0.7

    def mask(self, df: pd.DataFrame) -> pd.Series:
        return ((df['monomer_rmsd'] < self.max_monomer_rmsd) &
                (df['complex_rmsd'] < self.max_complex_rmsd) &
                (df['plddt_monomer_af2'] > self.min_plddt_monomer) &
                (df['plddt_complex_af2'] > self.min_plddt_complex))

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        filtered = df[self.mask(df)].reset_index(drop=True)
        print(f'There are {len(filtered)} passing designs')
        return filtered


def af2_command(config: PipelineConfig) -> str:
    '''Command line running the AF2 prediction script on the MPNN outputs.'''
    paths = config.paths
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'utils',
                          'af2_from_multistate_mpnn.py')
    return (f'python {script} \\\n'
            f'        -input_dir {paths.mpnn_seqs_dir}/ \\\n'
            f'        -output_dir {paths.af2_working_dir}/ \\\n'
            f'        -logging_dir {paths.logging_dir}/ \\\n'
            f'        -csv {paths.mpnn_log} \\\n'
            f'        -params {config.tools.colabdesign_params}')


def af2_job(config: PipelineConfig, **kwargs) -> SlurmJob:
    '''Default slurm resources for the AF2 predictions (one L40S GPU).'''
    settings = dict(name='msaf2', conda_env=config.tools.conda_env_design, conda_sh=config.tools.conda_sh,
                    partition='l40s', gpus=1, cpus=8, mem='32gb', time='24:00:00')
    settings.update(kwargs)
    return SlurmJob(**settings)


def plot_af2_scores(df: pd.DataFrame, output_png: str = None):
    '''Violin plots of the AF2 pLDDT and RMSD of both states. Saved to output_png if given.'''
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(1, 4, figsize=(13, 3), dpi=300)

    for axis, column in zip(ax, ['plddt_monomer_af2', 'plddt_complex_af2', 'monomer_rmsd', 'complex_rmsd']):
        sns.violinplot(data=df, y=column, ax=axis, linewidth=1)

    sns.despine()

    if output_png:
        plt.savefig(output_png, bbox_inches="tight")

    return fig
