"""Review gate and counterbalanced study materials; never invent observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def check_reviews(dataset, reviews):
    raw = dataset.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    cases = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    ids = {c['id'] for c in cases}
    if len(ids) != len(cases):
        raise ValueError('Duplicate case IDs')
    identities = []
    for path in reviews:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(ids) or {r['case_id'] for r in rows} != ids:
            raise ValueError(f'{path}: missing or duplicate cases')
        reviewers = {r['reviewer_id'].strip() for r in rows}
        if len(reviewers) != 1 or not next(iter(reviewers)):
            raise ValueError(f'{path}: one nonempty reviewer ID required')
        identities.extend(reviewers)
        for row in rows:
            if row['dataset_sha256'] != digest:
                raise ValueError(f'{path}: dataset changed after review')
            if any(row[key].strip().lower() != 'yes' for key in ('meaning_correct', 'oracle_correct', 'ambiguity_correct')):
                raise ValueError(f"{path}: unresolved review for {row['case_id']}")
    if len(identities) != 2 or len(set(identities)) != 2:
        raise ValueError('Two distinct reviewers required')
    return {'dataset_sha256': digest, 'cases': len(ids), 'reviewers': identities,
            'status': 'review_records_complete', 'note': 'Checks records, not actual reviewer independence or correctness.'}


def study_schedule(participants):
    # All six condition orders; task blocks rotate independently every six people.
    orders = [('structured', 'decomposed', 'dialogue'), ('structured', 'dialogue', 'decomposed'),
              ('decomposed', 'structured', 'dialogue'), ('decomposed', 'dialogue', 'structured'),
              ('dialogue', 'structured', 'decomposed'), ('dialogue', 'decomposed', 'structured')]
    for person in range(participants):
        for period, condition in enumerate(orders[person % 6]):
            block = 'ABC'[(period + person // 6) % 3]
            for task in range(1, 4):
                yield [f'P{person+1:03}', period+1, condition, f'{block}{task}']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    review = sub.add_parser('review')
    review.add_argument('dataset', type=Path)
    review.add_argument('review_a', type=Path)
    review.add_argument('review_b', type=Path)
    study = sub.add_parser('study')
    study.add_argument('--participants', type=int, default=18)
    study.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'review':
        print(json.dumps(check_reviews(args.dataset, [args.review_a, args.review_b]), indent=2))
    else:
        if args.participants < 1:
            parser.error('participants must be positive')
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / 'schedule.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['participant_id', 'period', 'condition', 'task_id'])
            writer.writerows(study_schedule(args.participants))
        with (args.output / 'observations.csv').open('x', newline='', encoding='utf-8') as stream:
            csv.writer(stream).writerow(['participant_id', 'period', 'condition', 'task_id', 'scenario_sha256',
                'started_utc', 'ended_utc', 'seconds', 'clarifications', 'reformulations', 'abandoned',
                'semantic_correct', 'model_feasible', 'ease_1_7', 'confidence_1_7', 'artifact_path', 'notes'])
        from build_pilot import build_cases
        cases = build_cases()
        with (args.output / 'tasks.jsonl').open('x', encoding='utf-8') as stream:
            for block, domain in zip('ABC', ('testing', 'teaching', 'production')):
                for index, family in enumerate(('before', 'ambiguous_scope', 'implication'), 1):
                    case = next(c for c in cases if c['id'] == f'{domain}.{family}.0')
                    task = dict(case, task_id=f'{block}{index}', goal=case['scripted_answer'] or case['question'])
                    stream.write(json.dumps(task, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
