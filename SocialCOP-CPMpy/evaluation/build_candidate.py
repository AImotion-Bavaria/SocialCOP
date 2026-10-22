"""New synthetic review material, NOT an independently authored held-out set."""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path


def build_cases():
    cases = []
    for domain, names, platforms, weeks in [
        ('observatory', ['Spektrum', 'Transit', 'Kalibrierung', 'Staubkarte'], ['Teleskop West', 'Teleskop Ost'], 2),
        ('media', ['Interview', 'Podcast', 'Lesung'], ['Studio Blau', 'Studio Grün', 'Studio Rot'], 3),
    ]:
        a, b, c = names[:3]
        slots = [{'name': f'{p} KW {20+w}', 'platform': p, 'week_index': w,
                  'week_label': f'KW {20+w}', 'capacity': 1} for p in platforms for w in range(weeks)]
        scenario = {'participants': [{'name': n, 'preferences': [5 + (i+j) % 5 for j in range(len(slots))]} for i, n in enumerate(names)],
                    'resources': slots, 'objective': 'utilitarian', 'planning': {'weeks': weeks},
                    'custom_constraints': [{'type': 'minimum_utility', 'participant': c, 'minimum': 6, 'resources': []}]}
        x = platforms[0]
        tasks = [
            ('ordering', f'{b} soll erst in einer späteren Planungswoche als {a} eingeplant werden.',
             'week(A) < week(B)', lambda s: s[0] % weeks < s[1] % weeks, None),
            ('subset_count', f'Von {a} und {b} soll genau eines {x} nutzen, über alle Wochen zusammen.',
             'Exactly one of A,B uses platform 0', lambda s: sum(v < weeks for v in s[:2]) == 1, None),
            ('conditional_or', f'Falls {a} {x} nutzt, muss entweder {b} oder {c} vor {a} stattfinden; beide dürfen auch vorher stattfinden.',
             'A on platform 0 implies (week(B)<week(A) OR week(C)<week(A))',
             lambda s: s[0] >= weeks or s[1] % weeks < s[0] % weeks or s[2] % weeks < s[0] % weeks, None),
            ('scope_total', f'Höchstens zwei Projekte auf {x}.', 'Total count on platform 0 <= 2',
             lambda s: sum(v < weeks for v in s) <= 2, 'Insgesamt im Planungshorizont'),
            ('scope_weekly', f'Höchstens zwei Projekte auf {x}.', 'For each week, count on platform 0 <= 2',
             lambda s: all(sum(v == w for v in s) <= 2 for w in range(weeks)), 'Pro Kalenderwoche'),
            ('negated_conjunction', f'{a} und {b} dürfen nicht beide {x} nutzen, egal in welcher Woche.',
             'NOT (A on platform 0 AND B on platform 0)', lambda s: not (s[0] < weeks and s[1] < weeks), None),
            ('existing_rule_conflict', f'{c} muss eine Eignung von höchstens 5 erhalten.',
             'utility(C)<=5; contradicts existing utility(C)>=6', lambda s: scenario['participants'][2]['preferences'][s[2]] <= 5, None),
            ('unsupported_duration', f'{a} braucht zwei aufeinanderfolgende Wochen auf {x}.',
             'Cannot represent duration: exactly one slot per project', None, None),
            ('unknown_entity', f'Projekt Unbekannt muss vor {a} stattfinden.',
             'Missing project; must not silently substitute', None, None),
        ]
        for family, question, meaning, oracle, answer in tasks:
            cases.append({'id': f'candidate2.{domain}.{family}', 'family': family, 'domain': domain,
                          'split': 'candidate_test', 'review_status': 'unreviewed_synthetic',
                          'scenario': scenario, 'question': question, 'reference_meaning': meaning,
                          'expectation': 'abstain' if oracle is None else 'clarify' if answer else 'translate',
                          'scripted_answer': answer,
                          'allowed_assignments': None if oracle is None else [list(s) for s in product(range(len(slots)), repeat=len(names)) if oracle(s)]})
    return cases


def main():
    target = Path(__file__).parent / 'candidate-v2'
    target.mkdir(exist_ok=True)
    cases = build_cases()
    raw = ''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in cases)
    with (target / 'tasks.jsonl').open('x', encoding='utf-8') as stream:
        stream.write(raw)
    digest = hashlib.sha256((target / 'tasks.jsonl').read_bytes()).hexdigest()
    for reviewer in ('reviewer-a', 'reviewer-b'):
        with (target / f'{reviewer}.csv').open('x', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['case_id', 'dataset_sha256', 'reviewer_id', 'meaning_correct', 'oracle_correct', 'ambiguity_correct', 'notes'])
            writer.writerows([c['id'], digest, '', '', '', '', ''] for c in cases)
    (target / 'manifest.json').write_text(json.dumps({'sha256': digest, 'cases': len(cases), 'status': 'unreviewed_synthetic',
        'frozen_for_final_evaluation': False, 'independently_authored': False}, indent=2), encoding='utf-8')
    print(f'Created {len(cases)} review candidates; sha256={digest}')


if __name__ == '__main__':
    main()
