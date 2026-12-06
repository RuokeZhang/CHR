"""Run one bounded, sequential Cube Double search inside a Tillicum allocation."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import time

MAX_ROUNDS = 20
ROOT = Path('search')
CODEX = Path('../../partnr/tools/codex').resolve()
BOUNDS = {
    'motion': (-4, 4), 'lift': (-4, 4), 'height': (-4, 4), 'contact': (-4, 4), 'release': (-4, 4),
    'window': (1, 50), 'mix': (0, 1), 'alpha': (0.1, 5), 'expectile': (0.55, 0.97),
}
CONTROL = dict(motion=0, lift=0, height=0, contact=0, release=0, window=5, mix=0, alpha=1, expectile=0.9)
FIRST = dict(CONTROL, motion=1, mix=1)


def read_score(directory):
    evaluation, = directory.glob('*/double/*/eval.csv')
    with evaluation.open() as stream:
        row, = csv.DictReader(stream)
    assert int(row['step']) == 100000
    tasks = [float(row[key]) for key in sorted(row) if key.startswith('evaluation/task')]
    assert len(tasks) == 5 and all(0 <= score <= 1 for score in tasks)
    mean = sum(tasks) / 5
    assert math.isclose(mean, float(row['evaluation/overall_success']), abs_tol=1e-8)
    return dict(tasks=tasks, mean=round(mean, 4))


def validate(proposal):
    for key, (low, high) in BOUNDS.items():
        value = proposal[key]
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(key)
    if type(proposal['window']) is not int:
        raise ValueError('window')


def propose(directory, history):
    fields = {key: {'type': 'integer' if key == 'window' else 'number'} for key in BOUNDS}
    fields.update(idea={'type': 'string'}, stop={'type': 'boolean'})
    schema = dict(type='object', properties=fields, required=list(fields), additionalProperties=False)
    schema_path = directory / 'schema.json'
    schema_path.write_text(json.dumps(schema))
    prompt = f"""Use only this prompt, no tools. Propose one new, interpretable experiment in English
for round {len(history)} of {MAX_ROUNDS} on state-based OGBench Cube Double play GCIQL.
Read every prior result first. All use 100k updates, seed 0, same simulator seeds, ten episodes per task.
Tasks in order: single pick/place, two pick/place variants, swap, stack. Scores are noisy development data.
Do not claim significance. Prefer testing one mechanism with a clear counterfactual over tuning many knobs.
In idea briefly interpret the previous result, explain your hypothesis and predict a task-level change.
You can stop early if further trials are uninformative. Always supply valid fields. Never duplicate a setting.
Actor goals are uniform future frames. With probability mix, take the higher scored of two such candidates.
Score is the weighted sum of motion (max cube displacement, zero below 5 mm), lift (max signed z change),
height (max z), contact (gripper contact in [0,1]), release (previous minus current contact).
XYZ is in decimeters. Changes are over window preceding steps clipped to the trajectory start.
Weights may be negative. With mix zero keep the baseline sampler. Alpha weights BC in DDPG+BC.
Expectile controls IQL value regression. Do not change rewards, evaluation or compute.
Inclusive numeric bounds: {json.dumps(BOUNDS)}. History: {json.dumps(history)}"""
    answer = directory / 'proposal.json'
    command = [str(CODEX), 'exec', '--ignore-user-config', '--ignore-rules', '--ephemeral',
               '--skip-git-repo-check', '-s', 'read-only', '-m', 'gpt-6.2-astra',
               '-c', 'model_reasoning_effort="xhigh"', '--output-schema', str(schema_path),
               '-o', str(answer), '-']
    with (directory / 'proposer.log').open('w') as log:
        subprocess.run(command, input=prompt, text=True, stdout=log, stderr=log, check=True, timeout=360)
    proposal = json.loads(answer.read_text())
    validate(proposal)
    return proposal


def main():
    ROOT.mkdir(exist_ok=True)
    deadline = int(os.environ.get('SLURM_JOB_END_TIME', time.time() + 4 * 3600))
    cache = ROOT / 'jax-cache'
    cache.mkdir(mode=0o700, exist_ok=True)
    os.environ['JAX_COMPILATION_CACHE_DIR'] = str(cache.resolve())
    os.environ['SEED'] = '0'
    history = []
    for number, (job, settings) in enumerate([('572463', CONTROL), ('572464', FIRST)]):
        history.append(dict(round=number, job=job, settings=settings, **read_score(Path('runs') / job)))
    report = ROOT / 'history.json'
    for number in range(2, MAX_ROUNDS + 1):
        directory = ROOT / f'round-{number:02d}'
        if not directory.exists():
            report.write_text(json.dumps(history, indent=2))
            if (ROOT / 'STOP').exists() or deadline - time.time() < 1200:
                print('Stopped before round', number)
                return
            directory.mkdir()
            print('Requesting Astra proposal', number)
            proposal = propose(directory, history)
            if proposal['stop']:
                print('Astra requested an early stop:', proposal['idea'])
                return
            if any(all(row['settings'][key] == proposal[key] for key in BOUNDS) for row in history):
                raise ValueError('Duplicate proposal')
            print('Starting', number, proposal)
            subprocess.run(['bash', 'cubes.sh', 'double', 'candidate', f'{number:02d}',
                            str(proposal['alpha']), str(proposal['expectile'])], check=True, timeout=1500)
        proposal = json.loads((directory / 'proposal.json').read_text())
        score = read_score(directory)
        history.append(dict(round=number, settings=proposal, **score))
        print('Completed', number, score)
    report.write_text(json.dumps(history, indent=2))


if __name__ == '__main__':
    main()
