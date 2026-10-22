from itertools import product

import pytest

from socialcop_web.count_input import platform_count
from socialcop_web.rule_dialog import decompose, translate_parts
from socialcop_web.semantic_eval import compare_rule
from test_semantic_eval import pilot


@pytest.mark.parametrize('case', [c for c in pilot() if c['family'] == 'ambiguous_scope'], ids=lambda c: c['id'])
def test_scope_answer_preserved_without_llm(case, monkeypatch):
    monkeypatch.setattr('socialcop_web.rule_dialog.urlopen', lambda *a, **k: pytest.fail('Unexpected LLM request'))
    scenario = case['scenario']
    question = case['question']
    first = decompose(question, scenario)
    assert first['clarification']
    for answer, weekly in [('Insgesamt im Planungshorizont', False), ('Pro Kalenderwoche', True)]:
        plan = decompose(question, scenario, [{'question': first['clarification'], 'answer': answer}])
        rule = translate_parts(plan, scenario)
        platform = scenario['resources'][0]['platform']
        allowed = []
        for assignment in product(range(len(scenario['resources'])), repeat=len(scenario['participants'])):
            selected = [scenario['resources'][i] for i in assignment if scenario['resources'][i]['platform'] == platform]
            valid = (all(sum(r['week_index'] == w for r in selected) <= 2 for w in {r['week_index'] for r in selected})
                     if weekly else len(selected) <= 2)
            if valid:
                allowed.append(list(assignment))
        assert compare_rule(scenario, rule, allowed)['equivalent'] is True


def test_invalid_and_unrelated_answers_do_not_select_scope():
    scenario = pilot()[0]['scenario']
    question = 'Höchstens zwei Projekte auf Labor'
    first = platform_count(question, scenario)
    for answer in ['ja', 'pro Woche und insgesamt', 'Insgesamt höchstens drei Projekte auf Labor']:
        result = platform_count(question, scenario, [{'question': first['clarification'], 'answer': answer}])
        assert result['clarification'] and result['options']
    assert platform_count(question, scenario, [{'question': 'Andere Frage', 'answer': 'insgesamt'}])['clarification']
    assert platform_count(question + ' und Thermal vor Battery', scenario) is None
    assert platform_count('Höchstens zwei Projekte auf Unbekannt', scenario) is None


def test_complete_scope_answer_and_retry():
    scenario = pilot()[0]['scenario']
    question = 'Hoechstens zwei Projekte auf Labor'
    first = platform_count(question, scenario)
    history = [{'question': first['clarification'], 'answer': 'ja'}]
    retry = platform_count(question, scenario, history)
    history.append({'question': retry['clarification'], 'answer': 'Insgesamt im Planungshorizont duerfen hoechstens zwei Projekte Labor nutzen, unabhaengig von der Woche.'})
    assert platform_count(question, scenario, history)['expression']['op'] == 'le'
