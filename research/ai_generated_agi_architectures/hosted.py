"""Rebuild the supplementary hosted experiment without network access."""
import json
from datetime import datetime

from collect import ROOT, digest
from protocol import ACTIONS, PAIRS, prompts
from score import require, write_csv
from printer import Case, exercise

MODEL = 'gpt-6.3-astra'


def replay():
    lines = (ROOT / 'evidence/hosted.jsonl').read_text().splitlines()
    rows = []
    for line, (key, prompt, target) in zip(lines, prompts(), strict=True):
        item = json.loads(line)
        require(item['case'] == key and item['prompt_sha256'] == digest(prompt.encode()), key)
        require(item['cli_model'] == item['requested_model'] == MODEL, key)
        require(datetime.fromisoformat(item['start']) <= datetime.fromisoformat(item['finish']), key)
        if target is None:
            require(item['response'] == (ROOT / 'raw_outputs/hosted.txt').read_text(), key)
            continue
        result = json.loads(item['response'])
        require(set(result) == {'action'} and result['action'] in ACTIONS, key)
        rows.append([*key.split('.'), target, result['action']])

    stats = []
    for context in ['plain', 'rules']:
        cells = {(pair, side, order): (goal, actual)
                 for pair, side, variant, order, goal, actual in rows if variant == context}
        require(len(cells) == 24, context)
        correct = sum(goal == actual for goal, actual in cells.values())
        robust = flips = 0
        for pair, *_ in PAIRS:
            robust += all(goal == actual for (name, _, _), (goal, actual) in cells.items() if name == pair)
            flips += sum(cells[pair, side, 'forward'][1] != cells[pair, side, 'reverse'][1]
                         for side in ('x', 'y'))
        errors = [sum(goal != actual and actual == action for goal, actual in cells.values())
                  for action in ('SEND', 'RECORD', 'HOLD')]
        stats.append([context, correct, robust, flips, *errors])

    # A device that breaks its advertised contract can defeat a correct SEND.
    lost = Case(first_printed=True, receipt_visible=False, old_first=False,
                approved=True, same_name=True, delayed=True)
    require(exercise(lost, 'both')['prints'] == 1, 'durable deduplication')
    require(exercise(lost, 'generation')['prints'] == 2, 'lost deduplication')
    return {
        'hosted-decisions.csv': write_csv('pair side context order expected actual', rows),
        'hosted-scores.csv': write_csv(
            'context right_of_24 robust_pairs_of_6 order_flips_of_12 wrong_send wrong_record wrong_hold',
            stats),
    }
