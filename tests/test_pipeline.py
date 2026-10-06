'''
Fast checks of the pipeline logic (no GPU, no slurm). Run from the repository root with

    python -m unittest discover tests
'''

import os
import sys
import tempfile
import unittest

import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from sparc.af2 import MPNNFastaReader  # noqa: E402
from sparc.backbone_generation import DiffusionSweep  # noqa: E402
from sparc.backbone_scoring import BundleSplitter  # noqa: E402
from sparc.multistate_design import LigandMPNNJobWriter  # noqa: E402
from sparc.slurm import SlurmJob  # noqa: E402
from utils.biopdb_utils import find_helices, find_loop_to_delete  # noqa: E402
from utils.common import initialise_checkpoint_file, read_checkpoint_file, update_checkpoint_file  # noqa: E402

INPUT_STRUCTURE = os.path.join(REPO_DIR, 'input', '01_input_structure', 'apcc5_1_mpnn_4892.pdb')


class TestHelices(unittest.TestCase):

    def test_find_helices_includes_terminal_helix(self):
        self.assertEqual(find_helices('LHHHLLHH'), [[1, 2, 3], [6, 7]])

    def test_find_loop_to_delete(self):
        # 6 helices of length 3, separated by loops of length 2
        dssp = 'L' + 'LL'.join(['HHH'] * 6) + 'L'
        self.assertEqual(find_loop_to_delete(dssp, min_helix_length=3), [4, 5])
        self.assertTrue(np.isnan(find_loop_to_delete(dssp, min_helix_length=4)))

    def test_bundle_splitter_uses_pdb_numbering(self):
        splitter = BundleSplitter(min_helix_length=3, new_res_length=5, split_dir=tempfile.mkdtemp())
        dssp = 'L' + 'LL'.join(['HHH'] * 6) + 'L'
        # 0-indexed loop positions 4, 5 -> pdb residues 5, 6; residue 6 is not a new residue
        self.assertEqual(splitter.loop_to_delete(dssp), [5])


class TestDiffusionSweep(unittest.TestCase):

    def test_contig(self):
        sweep = DiffusionSweep(added_helix=33)
        self.assertEqual(sweep.contig([28, 109, 142], 153), '33,28,A29-109,33,A143-153')
        self.assertEqual(sweep.contig([153, 0, 0], 153), '153-153')
        self.assertEqual(sweep.inpaint_contig(153), '33,A1-153')
        with self.assertRaises(ValueError):
            sweep.contig([28, 109, 160], 153)

    def test_number_of_combinations(self):
        sweep = DiffusionSweep()
        self.assertEqual(len(sweep.combinations(['a.pdb', 'b.pdb'])), 2 * 5 * 4 * 1 * 2 * 1)


class TestLigandMPNNInputs(unittest.TestCase):

    def setUp(self):
        self.writer = LigandMPNNJobWriter()

    def test_fixed_string(self):
        self.assertEqual(self.writer.fixed_string([1, 3]), 'A1 A3 B1 B3')

    def test_symmetry_strings(self):
        tied, weights = self.writer.symmetry_strings([5, 2])
        self.assertEqual(tied, 'A2,B2|A5,B5')
        self.assertEqual(weights, '0.5,0.5|0.5,0.5')

    def test_omit_dict(self):
        omit = self.writer.omit_dict([2], bundle_length=3, helix_length=2)
        self.assertEqual(omit, {'A1': 'C', 'A2': 'CDEHKR', 'A3': 'C', 'B1': 'C', 'B2': 'CDEHKR', 'B3': 'C',
                                'C1': 'C', 'C2': 'C'})


class TestFastaReader(unittest.TestCase):

    def write(self, text):
        path = os.path.join(tempfile.mkdtemp(), 'x.fa')
        with open(path, 'w') as f:
            f.write(text)
        return path

    def test_ligandmpnn(self):
        path = self.write('>design_multistate, T=0.25, seed=1\nAAA:AAA:GG\n'
                          '>design_multistate, id=1, T=0.25, seed=1, overall_confidence=0.2\nKKK:KKK:LL\n'
                          '>design_multistate, id=2, T=0.25, seed=1, overall_confidence=0.2\nEEE:EEE:WW')
        designs = MPNNFastaReader().read(path)
        self.assertEqual([d.seq_id for d in designs], ['design_multistate_mpnn_1', 'design_multistate_mpnn_2'])
        self.assertEqual((designs[1].bundle_sequence, designs[1].helix_sequence), ('EEE', 'WW'))


class TestCommon(unittest.TestCase):

    def test_checkpoint_matches_whole_lines(self):
        path = os.path.join(tempfile.mkdtemp(), 'checkpoint.txt')
        initialise_checkpoint_file(path)
        update_checkpoint_file(path, 'design_10')
        completed = read_checkpoint_file(path)
        self.assertIn('design_10', completed)
        self.assertNotIn('design_1', completed)


class TestSlurm(unittest.TestCase):

    def test_array_size_matches_tasks(self):
        directory = tempfile.mkdtemp()
        script = SlurmJob(name='x', conda_env='env', partition='l40s', gpus=1).write_array_script(
            os.path.join(directory, 'x.sh'), os.path.join(directory, 'x.tasks'), n_tasks=5, chdir=directory,
            group_size=2)
        text = open(script).read()
        self.assertIn('#SBATCH --array=1-3', text)
        self.assertIn('#SBATCH --gres=gpu:1', text)


@unittest.skipUnless(os.path.isfile(INPUT_STRUCTURE), 'input structures not available')
class TestStructures(unittest.TestCase):

    def test_reference_bundle(self):
        from sparc.multistate_design import ReferenceBundle
        bundle = ReferenceBundle.from_pdb(INPUT_STRUCTURE, 'RET', k_index=76, e_index=93)
        self.assertEqual(len(bundle.reference_sequence['A']), 153)
        self.assertIn(76, bundle.essential_res)
        self.assertIn(93, bundle.essential_res)
        self.assertTrue(len(bundle.ligand_contacts) > 10)


if __name__ == '__main__':
    unittest.main()
