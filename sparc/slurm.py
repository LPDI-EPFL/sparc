'''
Writing task files and slurm submission scripts.

The pipeline writes the commands for a step to a .tasks file (one command per
line) and a matching slurm array script that runs GROUP_SIZE lines of the task
file per array task. Generating the script together with the task file keeps
the --array range in sync with the number of tasks.

    job = SlurmJob(name='rfd', conda_env='Sparc', partition='l40s', gpus=1, time='0:30:00')
    script = job.write_array_script('rfd.sh', task_file='rfd.tasks', n_tasks=20, chdir=logs)
    job_id = submit(script)
'''

import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Optional

from sparc.config import default_conda_sh


def write_task_file(task_file: str, commands: list) -> int:
    '''
    Write one command per line to task_file (overwriting it).

    returns the number of tasks written
    '''
    os.makedirs(os.path.dirname(os.path.abspath(task_file)), exist_ok=True)

    with open(task_file, 'w') as fobj:
        for command in commands:
            fobj.write(command.rstrip('\n') + '\n')

    return len(commands)


@dataclass
class SlurmJob:
    '''
    Resources and environment of a slurm job.

    name - job name
    conda_env - conda environment (name or path) activated before running
    conda_sh - script sourced to make `conda activate` available
    partition - slurm partition (None for the default partition)
    gpus - number of GPUs (gres=gpu:N), 0 for CPU jobs
    cpus - cpus per task
    mem - memory, e.g. '32gb'
    time - wall time, e.g. '24:00:00'
    '''

    name: str
    conda_env: str
    conda_sh: str = field(default_factory=default_conda_sh)
    partition: Optional[str] = None
    gpus: int = 0
    cpus: int = 1
    mem: str = '32gb'
    time: str = '24:00:00'

    def _header(self, chdir: str, log_name: str, array: Optional[str] = None) -> list:
        lines = [
            '#!/bin/bash',
            f'#SBATCH --chdir {chdir}',
            f'#SBATCH --job-name={self.name}',
            '#SBATCH --nodes 1',
            '#SBATCH --ntasks 1',
            f'#SBATCH --cpus-per-task {self.cpus}',
        ]
        if array:
            lines.append(f'#SBATCH --array={array}')
        if self.partition:
            lines.append(f'#SBATCH --partition={self.partition}')
        if self.gpus:
            lines.append(f'#SBATCH --gres=gpu:{self.gpus}')
        lines += [
            f'#SBATCH --mem {self.mem}',
            f'#SBATCH --time {self.time}',
            f'#SBATCH --output={log_name}',
            '',
            'set -euo pipefail',
            '',
            f'source {self.conda_sh}',
            # conda activate scripts reference unset variables
            'set +u',
            f'conda activate {self.conda_env}',
            'set -u',
            '',
        ]
        return lines

    def write_array_script(self, script_path: str, task_file: str, n_tasks: int, chdir: str,
                           group_size: int = 1) -> str:
        '''
        Write a slurm array script that runs group_size lines of task_file per
        array task (array size = ceil(n_tasks / group_size)).

        returns the script path
        '''
        if n_tasks < 1:
            raise ValueError(f'No tasks to run for {self.name} ({task_file} is empty)')

        n_array = math.ceil(n_tasks / group_size)
        array = f'1-{n_array}'

        lines = self._header(chdir, f'{self.name}_%A_%a.log', array)
        lines += [
            f"TASK_FILE='{task_file}'",
            f'GROUP_SIZE={group_size}',
            '',
            'FIRST=$(( (SLURM_ARRAY_TASK_ID - 1) * GROUP_SIZE + 1 ))',
            'LAST=$(( SLURM_ARRAY_TASK_ID * GROUP_SIZE ))',
            'sed -n "${FIRST},${LAST}p" "$TASK_FILE" | bash -ex',
            '',
        ]

        return self._write(script_path, lines)

    def write_script(self, script_path: str, command: str, chdir: str) -> str:
        '''Write a single (non array) slurm script running command. Returns the script path.'''
        lines = self._header(chdir, f'{self.name}_%j.log')
        lines += [command, '']
        return self._write(script_path, lines)

    @staticmethod
    def _write(script_path: str, lines: list) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(script_path)), exist_ok=True)
        with open(script_path, 'w') as fobj:
            fobj.write('\n'.join(lines))
        os.chmod(script_path, 0o755)
        print(f'Wrote slurm script {script_path}')
        return script_path


def submit(script_path: str, extra_args: Optional[list] = None) -> str:
    '''
    Submit a script with sbatch.

    extra_args - additional sbatch arguments (override the #SBATCH lines),
                 e.g. ['--array=1-2'] to test only the first two tasks

    returns the job id
    '''
    command = ['sbatch', '--parsable']
    command += list(extra_args or [])
    command.append(script_path)

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'sbatch failed: {result.stderr.strip()}')

    job_id = re.split(r'[;\s]', result.stdout.strip())[0]
    print(f'Submitted {script_path} as job {job_id}')
    return job_id


# job states after which a job will not run any more
TERMINAL_STATES = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED',
                   'BOOT_FAIL', 'DEADLINE'}


def job_states(job_id: str) -> dict:
    '''
    Current state of every (array) task of a job, from sacct: {'123_1': 'COMPLETED', ...}.

    Pending array tasks that have not started yet are reported as one entry
    (e.g. '123_[2-10]': 'PENDING'). Returns an empty dict if slurm does not
    know the job yet.
    '''
    result = subprocess.run(['sacct', '-j', str(job_id), '-n', '-X', '-P', '-o', 'JobID,State'],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'sacct failed: {result.stderr.strip()}')

    states = {}
    for line in result.stdout.strip().splitlines():
        task, state = line.split('|')[:2]
        # e.g. 'CANCELLED by 1234' -> 'CANCELLED'
        states[task] = state.split()[0] if state else 'UNKNOWN'
    return states


def wait_for_jobs(job_ids, poll_seconds: int = 60) -> dict:
    '''
    Block until all (array) tasks of the given jobs have finished. Raises a
    RuntimeError if any task did not complete.

    job_ids - a job id or a list of job ids (None entries are ignored)
    poll_seconds - time between two checks

    returns {job_id: {task: state}}
    '''
    import time

    if isinstance(job_ids, (str, int)):
        job_ids = [job_ids]
    job_ids = [str(j) for j in job_ids if j is not None]

    last_summary = None
    while True:
        states = {job_id: job_states(job_id) for job_id in job_ids}
        all_states = [state for tasks in states.values() for state in tasks.values()]
        done = all(states.values()) and all(state in TERMINAL_STATES for state in all_states)

        summary = ', '.join(f'{state}: {all_states.count(state)}' for state in sorted(set(all_states)))
        if summary != last_summary:
            print(f"[{time.strftime('%H:%M:%S')}] jobs {', '.join(job_ids)} - {summary or 'waiting for slurm'}")
            last_summary = summary

        if done:
            break
        time.sleep(poll_seconds)

    failed = {task: state for tasks in states.values() for task, state in tasks.items() if state != 'COMPLETED'}
    if failed:
        raise RuntimeError(f'Some tasks did not complete: {failed}')

    return states
