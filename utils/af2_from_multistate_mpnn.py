"""
Run AF2 on the output of multistate MPNN, predicting the 5 helical bundle
(monomer, inactive state) and the 6 helical bundle (complex, active state) of
every designed sequence, and save the scores.

The main inputs are the directory where the multistate MPNN sequences (.fa) are
found, and the csv file made when setting up multistate MPNN
(04_multistate_mpnn_log.csv), which gives the models of the two states.

Outputs:
    <output_dir>/<seq_id>_{monomer,complex}_model_<n>_rank_1.pdb
    <logging_dir>/af2_scores.csv        (one row per sequence, appended)
    <logging_dir>/af2_checkpoint.txt    (resumable)

Example:
    python af2_from_multistate_mpnn.py -input_dir seqs/ -csv 04_multistate_mpnn_log.csv \\
        -output_dir af2/ -logging_dir 00_logging/
"""

import argparse
import os
import sys

# make the repository root importable, wherever the script is run from
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sparc.config import ToolPaths  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("-input_dir", type=str, required=True, help="the directory to search for sequences (.fa)")
    parser.add_argument("-csv", type=str, required=True, help="the multistate MPNN log csv file")
    parser.add_argument("-output_dir", type=str, required=True, help="the directory to output the PDB files into")
    parser.add_argument("-logging_dir", type=str, required=True,
                        help="the directory to output the csv and checkpoint files into")
    parser.add_argument('-params', type=str, default=ToolPaths().colabdesign_params,
                        help="Path to ColabDesign AF params")

    return parser.parse_args()


def main():
    args = parse_args()

    from sparc.af2_prediction import run_af2_predictions

    run_af2_predictions(input_dir=args.input_dir, csv=args.csv, output_dir=args.output_dir,
                        logging_dir=args.logging_dir, params_dir=args.params)


if __name__ == '__main__':
    main()
