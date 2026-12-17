"""Offline development audit of the production rule translator.

Uses the existing pilot's independent predicates. These familiar synthetic
examples are development checks, not a held-out estimate of general accuracy.
Run from SocialCOP-CPMpy: python evaluation/audit_translation.py
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from build_pilot import build_cases
from socialcop_web.rule_dialog import prepare_requirement, translate_parts
from socialcop_web.semantic_eval import compare_rule


def run():
    observations = []

    def no_inference(*args, **kwargs):
        raise AssertionError('Unexpected model request in offline audit')

    with patch('socialcop_web.flexible_input.urlopen', no_inference), patch('socialcop_web.rule_dialog.urlopen', no_inference):
        for case in build_cases():
            observation = {'id': case['id'], 'expectation': case['expectation']}
            try:
                plan = prepare_requirement(case['question'], case['scenario'])
                observation['asked_clarification'] = bool(plan['clarification'])
                if plan['clarification'] and case['expectation'] == 'clarify':
                    plan = prepare_requirement(case['question'], case['scenario'], [
                        {'question': plan['clarification'], 'answer': case['scripted_answer']}])
                if plan['clarification']:
                    observation.update(status='correct_abstention' if case['expectation'] == 'abstain' else 'unresolved',
                                       clarification=plan['clarification'])
                elif case['expectation'] == 'abstain':
                    observation['status'] = 'incorrect_acceptance'
                elif case['expectation'] == 'clarify' and not observation['asked_clarification']:
                    observation['status'] = 'silent_scope_choice'
                else:
                    rule = translate_parts(plan, case['scenario'])
                    intrinsic = compare_rule(case['scenario'], rule, case['allowed_assignments'])
                    contextual = compare_rule(case['scenario'], rule, case['allowed_assignments'], contextual=True)
                    observation.update(status='equivalent' if intrinsic['equivalent'] is True and contextual['equivalent'] is True else 'mismatch',
                                       intrinsic=intrinsic, contextual=contextual)
            except Exception as exc:
                observation.update(status='error', error=str(exc))
            observations.append(observation)
    source = Path(__file__).resolve().parents[1] / 'src' / 'socialcop_web'
    return {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'scope': 'Offline development audit; existing unreviewed synthetic pilot; no LLM inference; not a general accuracy estimate.',
            'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(source.glob('*.py'))},
            'counts': dict(Counter(item['status'] for item in observations)), 'observations': observations}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'translation-v4-audit.json')
    args = parser.parse_args()
    report = run()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['counts']))
    sys.exit(0 if set(report['counts']) <= {'equivalent', 'correct_abstention'} else 1)
