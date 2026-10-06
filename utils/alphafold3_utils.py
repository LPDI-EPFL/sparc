'''
Utilities for running and parsing AlphaFold3.

- create_af3_command        - command line for one AF3 run over a directory of jsons
- distribute_files          - split input jsons into several sub directories (one per job)
- check_af3_completion      - which input jsons have a finished prediction
- restart_af3_predictions   - redistribute unfinished jsons and write new tasks
- collect_af3_scores        - gather pLDDT / ipTM / pTM of every prediction into a dataframe

AF3 writes one sub directory per prediction (named after the json 'name',
lower cased), containing <name>_model.cif, <name>_data.json,
<name>_summary_confidences.json, <name>_confidences.json and
<name>_ranking_scores.csv (written last, so used as the completion marker).
'''

import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.common import make_directory


def create_af3_command(input_dir: str, output_dir: str, af3_script: str, model_dir: str, db_dir: str,
                       run_data_pipeline: bool = False) -> str:
    '''
    Command line to run AF3 on every json in input_dir, writing to output_dir.

    af3_script, model_dir, db_dir - AF3 install locations (config.tools.af3_*)

    run_data_pipeline - False to skip MSA / template search (single sequence
                        mode, the json must then provide empty MSAs)
    '''
    return (f'python {af3_script} '
            f'--model_dir=\'{model_dir}\' '
            f'--db_dir=\'{db_dir}\' '
            f'--input_dir=\'{input_dir}\' '
            f'--output_dir=\'{output_dir}\' '
            f'--run_data_pipeline=\'{str(run_data_pipeline).lower()}\'')


def distribute_files(files: list, parent_dir: str, num_dirs: int, prefix: str = 'input_') -> list:
    '''
    Move files into num_dirs sub directories <parent_dir>/<prefix><i> (i from 1),
    in contiguous, near equal sized chunks.

    The number of directories is capped at the number of files so that no
    empty directories (= empty jobs) are created.

    returns the list of sub directories that were filled (empty if there are no files)
    '''
    files = sorted(files)
    if not files:
        print(f'No files to distribute in {parent_dir}')
        return []

    num_dirs = max(1, min(num_dirs, len(files)))

    sub_dirs = []

    for i, chunk in enumerate(np.array_split(np.array(files, dtype=object), num_dirs), start=1):
        sub_dir = os.path.join(parent_dir, f'{prefix}{i}')
        make_directory(sub_dir)
        for file in chunk:
            shutil.move(file, os.path.join(sub_dir, os.path.basename(file)))
        sub_dirs.append(sub_dir)

    print(f'Moved {len(files)} files into {len(sub_dirs)} directories in {parent_dir}')

    return sub_dirs


def check_af3_completion(input_directory, output_directory):
    '''
    Check which of the input json files have been completed.

    input_directory - the top level input directory, it can contain several sub
                      directories if the job has been split up
    output_directory - a single directory where every sub directory is a
                       prediction (all inputs must point to this directory)

    If a job has begun but not completed, its directory exists but the
    ranking_scores.csv file does not: it is reported as partially complete.

    If a directory in the output directory does not match an input json (most
    frequently because a prediction was duplicated and AF3 appended a
    timestamp to the directory name) it is reported as unrecognised. Delete
    these before collecting the scores so that they do not interfere.

    returns: complete, partially_complete, incomplete, unrecognised (lists of names)
    '''

    jsons = glob.glob(f'{input_directory}/**/*.json', recursive=True)
    input_job_names = {os.path.basename(x).split('.json')[0].lower() for x in jsons}

    complete = []
    partially_complete = []
    unrecognised = []

    folders = os.listdir(output_directory) if os.path.isdir(output_directory) else []

    for folder in folders:
        job_name = os.path.basename(folder)
        folder_path = os.path.join(output_directory, folder)

        if not os.path.isdir(folder_path):
            continue

        if job_name not in input_job_names:
            unrecognised.append(job_name)
        elif f'{job_name}_ranking_scores.csv' in os.listdir(folder_path):
            complete.append(job_name)
        else:
            partially_complete.append(job_name)

    incomplete = sorted(x for x in input_job_names if x not in complete and x not in partially_complete)

    print(f'Found {len(jsons)} json files in input directory: {input_directory}. \n')
    print(f'{len(complete)} predictions have been completed.')
    print(f'{len(partially_complete)} predictions are partially complete')
    print(f'There are {len(incomplete)} incomplete predictions.')
    print(f'There are {len(unrecognised)} unrecognised predictions (matching json not found).\n')

    return complete, partially_complete, incomplete, unrecognised


def collect_af3_scores(scores_directory):
    '''
    Collect basic AF3 scores from an output directory.

    The expected input is the output directory from af3 - each sub directory in
    this directory is a prediction.

    Note there are 4 possible molecule types - protein, ligand, dna, and rna.

    Columns of the returned dataframe:

        id                          - prediction name
        path                        - top ranked model (.cif)
        molecule_type               - {chain: molecule type}
        sequences                   - {chain: sequence} (protein, dna, rna)
        plddt_chain_<X>             - mean atom pLDDT per chain
        mean_<type>_plddt           - mean atom pLDDT per molecule type (nan if absent)
        iptm, ptm

    returns a pandas dataframe
    '''

    out = {}
    failed = []

    elements = sorted(os.listdir(scores_directory))

    print(f'Parsing {len(elements)} predictions')

    for element in tqdm(elements):
        directory = os.path.join(scores_directory, element)

        if not os.path.isdir(directory):
            continue

        # the 3 json files that we need
        data = os.path.join(directory, element + '_data.json')
        summary = os.path.join(directory, element + '_summary_confidences.json')
        details = os.path.join(directory, element + '_confidences.json')

        try:
            with open(data, 'r') as fobj:
                meta_data = json.load(fobj)
            with open(summary, 'r') as fobj:
                summary_data = json.load(fobj)
            with open(details, 'r') as fobj:
                detail_data = json.load(fobj)
        except FileNotFoundError:
            failed.append(element)
            continue

        id = meta_data['name']

        scores = {'path': os.path.join(directory, element + '_model.cif')}

        # the chains in the prediction, their molecule types, and sequences
        molecule_types = {}
        sequences = {}

        for item in meta_data['sequences']:
            for molecule_type, value in item.items():
                chain = value['id']
                molecule_types[chain] = molecule_type
                if molecule_type in ['protein', 'dna', 'rna']:
                    sequences[chain] = value['sequence']

        scores['molecule_type'] = molecule_types
        scores['sequences'] = sequences

        chains_np = np.array(detail_data['atom_chain_ids'])
        plddt_np = np.array(detail_data['atom_plddts'])

        # per chain plddt
        for chain in molecule_types.keys():
            mask = np.isin(chains_np, chain)
            scores[f'plddt_chain_{chain}'] = np.average(plddt_np[mask])

        # mean plddt by molecule type
        for molecule_type in ['protein', 'ligand', 'rna', 'dna']:
            type_chains = [x for x, y in molecule_types.items() if y == molecule_type]
            if type_chains:
                scores[f'mean_{molecule_type}_plddt'] = np.average(plddt_np[np.isin(chains_np, type_chains)])
            else:
                scores[f'mean_{molecule_type}_plddt'] = np.nan

        scores['iptm'] = summary_data['iptm']
        scores['ptm'] = summary_data['ptm']

        out[id] = scores

    df = pd.DataFrame().from_dict(out, orient='index').reset_index().rename(columns={"index": "id"})

    print(f'Collected scores for {len(df)} predictions\n')

    if failed:
        print(f'{len(failed)} predictions could not be loaded')
        print('Failed predictions:')
        print(failed)

    return df


def restart_af3_predictions(input_directory, output_directory, complete, partially_complete, task_file,
                            num_dirs=1, **command_kwargs):
    '''
    Redistribute af3 jsons to restart unfinished predictions.

    input_directory: the top level input directory - will be subdivided again
    output_directory: the output directory, all jobs point to this directory
    complete: names of completed predictions (their jsons are moved to <input>/complete)
    partially_complete: names of partially completed predictions (the partial
                        prediction is deleted so that it is rerun)
    task_file: the task file to append the new jobs to
    num_dirs: the number of sub directories to divide the remaining jsons into
    command_kwargs: passed to create_af3_command (af3_script, model_dir, db_dir)

    writes the task file, returns the list of new input sub directories
    '''

    completed_dir = os.path.join(input_directory, 'complete')
    make_directory(completed_dir)

    complete = set(complete)
    partially_complete = set(partially_complete)

    jsons_moved = 0
    partial_predictions_deleted = 0

    for file in glob.glob(f'{input_directory}/**/*.json', recursive=True):
        if os.path.dirname(file) == completed_dir:
            continue

        file_name = os.path.basename(file).split('.json')[0].lower()

        if file_name in complete:
            shutil.move(file, os.path.join(completed_dir, os.path.basename(file)))
            jsons_moved += 1
        elif file_name in partially_complete:
            partial_dir = os.path.join(output_directory, file_name)
            if os.path.isdir(partial_dir):
                shutil.rmtree(partial_dir)
                partial_predictions_deleted += 1

    print(f'Moved {jsons_moved} json files to {completed_dir}')
    print(f'{partial_predictions_deleted} partial predictions have been deleted')

    jsons_remaining = [x for x in glob.glob(f'{input_directory}/**/*.json', recursive=True)
                       if os.path.dirname(x) != completed_dir]

    print(f'\nFound {len(jsons_remaining)} json files remaining in {input_directory}')

    if not jsons_remaining:
        return []

    # move the remaining files to a fresh set of directories so that old
    # (now emptied) input directories are not reused
    restart_parent = os.path.join(input_directory, 'restart')
    sub_dirs = distribute_files(jsons_remaining, restart_parent, num_dirs)

    with open(task_file, 'a+') as f:
        for sub_dir in sub_dirs:
            f.write(create_af3_command(sub_dir, output_directory, **command_kwargs) + '\n')

    print(f'Wrote {len(sub_dirs)} tasks to task file {task_file}\n')

    return sub_dirs
