'''
Common utilities for protein design / dry lab work.

These helpers are not tied to any particular design software. They cover:

- directory and file handling (making directories, copying results off scratch)
- simple resumable logging (a CSV of scores plus a checkpoint text file)
- small parsing helpers (values stored as strings in CSV files, sorted globs)
'''

import ast
import csv
import glob
import os
import shutil
from csv import DictWriter


# =============================================================================
# Directories and files
# =============================================================================

def make_directory(directory: str):
    '''
    Make a directory (including any missing parent directories) if it does not
    already exist.

    directory - path to the directory to make

    no returns
    '''
    if not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
        print(f'Made directory: {directory}')


def save_from_scratch(file: str, new_dir: str) -> str:
    '''
    Copy a single file into new_dir (e.g. from /scratch to /work), keeping its
    basename. new_dir is created if needed.

    returns the path of the copied file
    '''
    make_directory(new_dir)

    new_fname = os.path.join(new_dir, os.path.basename(file))

    shutil.copyfile(file, new_fname)

    return new_fname


def copy_files_from_dataframe(input_dataframe, column, output_directory):
    '''
    Copy all of the file paths from a column in an input dataframe to an output
    directory, e.g. to move pdb files from one file system to another.

    input_dataframe - pandas dataframe holding the paths
    column - name of the column with the file paths
    output_directory - where to copy the files to (created if needed)

    Files that already exist in output_directory are skipped. Raises
    FileNotFoundError if a file is missing.
    '''

    make_directory(output_directory)

    num_files_moved = 0
    num_files_skipped = 0

    for file in input_dataframe[column]:

        if not os.path.isfile(file):
            raise FileNotFoundError(f'Error: file {file} not found.')

        output_path = os.path.join(output_directory, os.path.basename(file))

        if os.path.isfile(output_path):
            num_files_skipped += 1
            continue

        shutil.copyfile(file, output_path)
        num_files_moved += 1

    print(f'Moved {num_files_moved} files to {output_directory}. Skipped {num_files_skipped} files (already exist).')


def get_reference_pdb(file: str, reference_dir: str, split_on: str) -> str:
    '''
    Find a reference pdb by splitting a new file name on a certain string.

    For instance, if the new file is backbone_23_mpnn_35.pdb and
    split_on = '_mpnn_', the reference pdb is <reference_dir>/backbone_23.pdb

    raises FileNotFoundError if the expected reference does not exist
    '''

    backbone_id = os.path.basename(file).split(split_on)[0] + '.pdb'

    expected_ref_pdb = os.path.join(reference_dir, backbone_id)

    if not os.path.isfile(expected_ref_pdb):
        raise FileNotFoundError(f'Reference PDB {expected_ref_pdb} not found in {reference_dir} (for {file})')

    return expected_ref_pdb


# =============================================================================
# Resumable logging: a CSV of scores + a checkpoint file
# =============================================================================

def initialise_checkpoint_file(file: str):
    '''
    Initialise a simple text file for checkpointing progress.

    Each completed item is written on its own line (see update_checkpoint_file).
    If the file already exists it is left untouched so that a run can resume.

    no returns
    '''
    if os.path.isfile(file):
        print('Checkpoint file found')
    else:
        print('No checkpoint file found, making checkpoint file')
        with open(file, 'w', newline='', encoding='utf-8') as f:
            f.write('Completed:\n')


def read_checkpoint_file(file: str) -> set:
    '''
    Return the set of ids recorded as completed in a checkpoint file.

    Matching is done on whole lines (not substrings) so that e.g. 'design_1'
    is not marked complete because 'design_10' is.
    '''
    if not os.path.isfile(file):
        return set()

    with open(file, 'r', encoding='utf-8') as f:
        return {line.strip() for line in f if line.strip()}


def update_checkpoint_file(file: str, id: str):
    '''
    Add a line to the checkpoint file.

    id - the file name or sample id to be tracked for checkpointing
    '''
    with open(file, 'a', newline='', encoding='utf-8') as f:
        f.write(id + '\n')


def initialise_csv_file(file: str, columns: list):
    '''
    Initialise a CSV file to write scores to progressively.

    Writes the columns as headers for the data. Columns must be a list of
    headers that matches the data to be written with write_to_csv.

    If the file already exists, takes no action (new rows are appended).
    '''
    try:
        with open(file, 'x', newline='', encoding='utf-8') as csvfile:
            csv.writer(csvfile).writerow(columns)
    except FileExistsError:
        print(f'The csv file {file} already exists, appending new scores to file')


def write_to_csv(file: str, columns: list, dictionary: dict):
    '''
    Append a dictionary of scores as one row of an existing csv file.

    The file must already exist and be initialised with the list of headers
    (columns), see initialise_csv_file.
    '''
    with open(file, 'a', newline='', encoding='utf-8') as f_object:
        DictWriter(f_object, fieldnames=columns).writerow(dictionary)


# =============================================================================
# Parsing helpers
# =============================================================================


def parse_literal(value):
    '''
    Convert a python literal that was stored as a string in a CSV file (e.g. a
    list of residues '[1, 2, 3]' or a dictionary of sequences) back into a
    python object.

    Values that are already python objects are returned unchanged. Uses
    ast.literal_eval, which is a safe replacement for eval().
    '''
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def find_files(directory: str, pattern: str = '*.pdb', recursive: bool = False) -> list:
    '''
    Sorted glob of files in a directory, so that iteration order is reproducible.
    '''
    if recursive:
        return sorted(glob.glob(os.path.join(directory, '**', pattern), recursive=True))
    return sorted(glob.glob(os.path.join(directory, pattern)))
