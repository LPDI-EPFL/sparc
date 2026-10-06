'''
AlphaFold2 (ColabDesign) prediction of multistate MPNN designs in the inactive
(monomer) and active (complex) states.

Importing this module imports jax / ColabDesign / PyRosetta, so it is only used
by the prediction script (utils/af2_from_multistate_mpnn.py) on a GPU node.
'''

import glob
import os
import random
import warnings

import pandas as pd

from sparc.af2 import MPNNFastaReader, MPNNSequence
from utils.biopdb_utils import align_pdbs
from utils.common import (initialise_checkpoint_file, initialise_csv_file, make_directory, read_checkpoint_file,
                          update_checkpoint_file, write_to_csv)
from utils.pyrosetta_utils import ensure_pyrosetta_initialised, get_surface_apolar_fraction

warnings.filterwarnings("ignore", category=FutureWarning)

from colabdesign import mk_af_model  # noqa: E402
from utils.colabdesign_utils import rank_and_write_pdb  # noqa: E402


class MultistateAF2Predictor:
    '''
    Predict each sequence as a monomer (5 helical bundle) and as a complex
    (bundle + 6th helix), and compare with the target states.

    params_dir - ColabDesign AlphaFold2 parameters
    num_recycles - recycles for both predictions
    monomer_models - AF2 models used for the monomer (the best by pLDDT is kept)
    '''

    COLUMNS = ['id', 'sequence_hb_5', 'sequence_sixth_helix', 'path_monomer_af2',
               'path_complex_af2', 'plddt_monomer_af2', 'plddt_complex_af2', 'i_ptm',
               'surf_apolar_frac', 'monomer_rmsd', 'complex_rmsd']

    def __init__(self, params_dir: str, num_recycles: int = 3, monomer_models=(0, 1, 2, 3, 4)):
        self.num_recycles = num_recycles
        self.monomer_models = list(monomer_models)

        ensure_pyrosetta_initialised()

        # complex: the active backbone is used to set up the inputs (chains and
        # lengths), but not as a template
        self.complex_model = mk_af_model(protocol='fixbb', use_templates=False, initial_guess=False,
                                         data_dir=params_dir)

        # monomer: hallucination protocol = prediction from sequence only
        self.monomer_model = mk_af_model(protocol='hallucination', use_templates=False, data_dir=params_dir)

    def predict_monomer(self, sequence: str, name: str, inactive_model_path: str) -> dict:
        self.monomer_model.prep_inputs(length=len(sequence))
        self.monomer_model.predict(seq=sequence, num_recycles=self.num_recycles, models=self.monomer_models,
                                   num_models=len(self.monomer_models))

        pdbs, _ = rank_and_write_pdb(self.monomer_model, name)
        monomer_path = pdbs[0]

        pose_scores = {
            'path_monomer_af2': monomer_path,
            'plddt_monomer_af2': round(self.monomer_model.aux["log"]["plddt"], 4),
            'monomer_rmsd': align_pdbs(inactive_model_path, monomer_path),
            'surf_apolar_frac': get_surface_apolar_fraction(monomer_path),
        }
        return pose_scores

    def predict_complex(self, sequence_w_helix: str, name: str, active_model_path: str) -> dict:
        self.complex_model.prep_inputs(pdb_filename=active_model_path, chain='A,B')
        self.complex_model.set_seq(sequence_w_helix)
        self.complex_model.predict(num_recycles=self.num_recycles)

        pdbs, _ = rank_and_write_pdb(self.complex_model, name)
        complex_path = pdbs[0]

        log = self.complex_model.aux["log"]
        return {
            'path_complex_af2': complex_path,
            'plddt_complex_af2': round(log["plddt"], 4),
            'i_ptm': round(log["i_ptm"], 4),
            # a quick check that the 6 helical bundle was made correctly
            'complex_rmsd': align_pdbs(active_model_path, complex_path),
        }

    def predict(self, design: MPNNSequence, active_model_path: str, inactive_model_path: str,
                output_dir: str) -> dict:
        '''Predict both states of one design. Returns a row of COLUMNS.'''
        sequence = design.bundle_sequence
        helix_sequence = design.helix_sequence

        print(f'Predicting: {design.seq_id}')
        print(f'Sequence: {sequence}\n')

        scores = {'id': design.seq_id, 'sequence_hb_5': sequence, 'sequence_sixth_helix': helix_sequence}
        scores.update(self.predict_monomer(sequence, os.path.join(output_dir, f'{design.seq_id}_monomer'),
                                           inactive_model_path))
        scores.update(self.predict_complex(sequence + helix_sequence,
                                           os.path.join(output_dir, f'{design.seq_id}_complex'),
                                           active_model_path))
        return scores


def run_af2_predictions(input_dir: str, csv: str, output_dir: str, logging_dir: str, params_dir: str):
    '''
    Predict every sequence of every fasta file in input_dir (resumable).

    csv - the multistate MPNN log (04_multistate_mpnn_log.csv), used to find
          the active (hb_6_processed) and inactive (reference_pdb_path) models

    The fasta files are shuffled, so that several jobs started on the same
    input directory are unlikely to work on the same file at the same time
    (duplicates are removed during analysis).
    '''
    print('\n===== Loading Input =====')
    print(f'Loading input directory: {input_dir}')

    fasta_files = sorted(glob.glob(os.path.join(input_dir, '*.fa')))
    print(f'Found {len(fasta_files)} fasta files')

    make_directory(output_dir)
    make_directory(logging_dir)

    log_csv = os.path.join(logging_dir, 'af2_scores.csv')
    checkpoint_file = os.path.join(logging_dir, 'af2_checkpoint.txt')
    initialise_csv_file(log_csv, columns=MultistateAF2Predictor.COLUMNS)
    initialise_checkpoint_file(checkpoint_file)

    # map each MPNN output fasta to the models of its two states
    df = pd.read_csv(csv)
    models = {os.path.basename(pdb).replace('.pdb', '.fa'): (active, inactive)
              for pdb, active, inactive in zip(df['multistate_pdb'], df['hb_6_processed'], df['reference_pdb_path'])}

    predictor = MultistateAF2Predictor(params_dir)
    reader = MPNNFastaReader()

    random.shuffle(fasta_files)

    for fasta in fasta_files:
        file_basename = os.path.basename(fasta)
        print(f'Opening file: {file_basename}')

        if file_basename not in models:
            print(f'Warning: {file_basename} not found in {csv}, skipping')
            continue

        active_model_path, inactive_model_path = models[file_basename]

        for design in reader.read(fasta):
            checkpoint_id = f'{design.seq_id}_seq'

            # re-read so that several jobs can share the same checkpoint file
            if checkpoint_id in read_checkpoint_file(checkpoint_file):
                print(f'Sequence {checkpoint_id} already done, skipping')
                continue

            scores = predictor.predict(design, active_model_path, inactive_model_path, output_dir)

            write_to_csv(log_csv, MultistateAF2Predictor.COLUMNS, scores)
            update_checkpoint_file(checkpoint_file, checkpoint_id)

    print('\n===== Predictions complete =====')
