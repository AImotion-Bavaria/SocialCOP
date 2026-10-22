"""Uniform terminal study client. Pilot first; do not expose reference outcomes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from socialcop_web import flexible_input, rule_dialog
from socialcop_web.benchmark import trace_requests
from socialcop_web.semantic_eval import compare_rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--participant', required=True)
    parser.add_argument('--condition', choices=['structured', 'decomposed', 'dialogue'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.tasks.read_text(encoding='utf-8').splitlines()]
    task = next(t for t in tasks if t['task_id'] == args.task)
    scenario = task['scenario']
    # Exclusive output prevents accidental replacement of an observation.
    with args.output.open('x', encoding='utf-8') as output:
        record = {'participant_id': args.participant, 'condition': args.condition, 'task_id': args.task,
                  'started_utc': datetime.now(timezone.utc).isoformat(), 'events': [],
                  'scenario': scenario, 'scenario_sha256': hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()}
        output.write(json.dumps(record, ensure_ascii=False) + '\n')
        output.flush()
        print(task['goal'])
        print(json.dumps(flexible_input.model_catalog(scenario), ensure_ascii=False, indent=2))
        start = time.monotonic()
        rule = None
        with trace_requests() as calls:
            for attempt in range(3):
                question = input('Regel eingeben (leer = abbrechen): ').strip()
                if not question or time.monotonic() - start >= 240:
                    break
                record['events'].append({'input': question, 'attempt': attempt})
                try:
                    if args.condition == 'structured':
                        rule = flexible_input.parse_expression(question, scenario)
                    else:
                        history = []
                        for round_number in range(4):
                            plan = rule_dialog.decompose(question, scenario, history)
                            if plan['clarification'] is None:
                                rule = rule_dialog.translate_parts(plan, scenario)
                                break
                            print(plan['clarification'])
                            record['events'].append({'clarification': plan['clarification']})
                            if args.condition != 'dialogue' or round_number == 3 or time.monotonic() - start >= 240:
                                break
                            answer = input('Antwort (leer = keine Antwort): ').strip()
                            if not answer:
                                break
                            history.append({'question': plan['clarification'], 'answer': answer})
                            record['events'].append({'answer': answer})
                    if rule is not None:
                        break
                except (ValueError, RuntimeError) as exc:
                    print(str(exc))
                    record['events'].append({'error': str(exc)})
                print('Du kannst die Regel vollständig neu formulieren.')
        record.update(seconds=time.monotonic()-start, ended_utc=datetime.now(timezone.utc).isoformat(), rule=rule, calls=calls)
        record['timed_out'] = record['seconds'] >= 240
        record['semantic_correct'] = False if rule is None or record['timed_out'] else compare_rule(scenario, rule, task['allowed_assignments'])['equivalent']
        for field, label in [('ease_1_7', 'Leichtigkeit (1 sehr schwer, 7 sehr leicht)'), ('confidence_1_7', 'Zuversicht (1 sehr unsicher, 7 sehr sicher)')]:
            answer = input(label + ': ').strip()
            record[field] = int(answer) if answer in list('1234567') else None
        output.write(json.dumps(record, ensure_ascii=False) + '\n')
        print('Aufgabe abgeschlossen. Die Bewertung wird nach der Studie ausgewertet.')


if __name__ == '__main__':
    main()
