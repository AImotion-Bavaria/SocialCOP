"""Semantic checks use independent predicates over every assignment."""
from copy import deepcopy
from itertools import product

import pytest

from socialcop_web import flexible_input, rule_dialog, chat
from socialcop_web.semantic_input import semantic_constraint
from socialcop_web.semantic_eval import compare_rule


def scenario():
    return {'participants': [{'name': name, 'preferences': ratings} for name, ratings in (
        ('Alpha', [9, 3, 6, 8]), ('Beta', [4, 9, 7, 2]), ('Gamma', [5, 8, 3, 9]))],
        'resources': [{'name': f'{platform} KW {week}', 'platform': platform,
                       'week_index': week - 30, 'week_label': f'KW {week}', 'capacity': 2}
                      for platform in ('Labor', 'Auto') for week in (30, 31)],
        'planning': {'weeks': 2}, 'explain': False}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('Recognized grammar must not call an LLM')
    monkeypatch.setattr(flexible_input, 'urlopen', unexpected)
    monkeypatch.setattr(rule_dialog, 'urlopen', unexpected)


@pytest.mark.parametrize('question,predicate', [
    ('Alpha muss Labor erhalten.', lambda a, b, c: a < 2),
    ('Alpha darf Labor nicht nutzen.', lambda a, b, c: a >= 2),
    ('Alpha muss Labor KW 30 oder Auto KW 31 erhalten.', lambda a, b, c: a in (0, 3)),
    ('Fuer Alpha sind ausschliesslich Labor KW 30 und Auto KW 31 erlaubt.', lambda a, b, c: a in (0, 3)),
    ('Wenn Alpha Labor erhaelt, muss Beta nach Alpha stattfinden.', lambda a, b, c: a >= 2 or b % 2 > a % 2),
    ('Alpha darf Labor nur erhalten, wenn Beta vorher stattfindet.', lambda a, b, c: a >= 2 or b % 2 < a % 2),
    ('Nur wenn Beta vor Alpha stattfindet, darf Alpha Labor erhalten.', lambda a, b, c: a >= 2 or b % 2 < a % 2),
    ('Wenn Alpha Labor KW 31 erhaelt, muss Beta vorher stattfinden und Gamma mindestens Eignung 8 erhalten.',
     lambda a, b, c: a != 1 or (b % 2 < a % 2 and [5, 8, 3, 9][c] >= 8)),
    ('Alpha muss in derselben Woche wie Beta oder spaeter stattfinden.', lambda a, b, c: a % 2 >= b % 2),
    ('Alpha und Beta muessen Eignung mindestens 7 haben.', lambda a, b, c: [9, 3, 6, 8][a] >= 7 and [4, 9, 7, 2][b] >= 7),
    ('Alle Projekte muessen Eignung mindestens 6 haben.', lambda a, b, c: all(v >= 6 for v in ([9, 3, 6, 8][a], [4, 9, 7, 2][b], [5, 8, 3, 9][c]))),
    ('Mindestens ein Projekt muss Eignung mindestens 9 erhalten.', lambda a, b, c: any(v >= 9 for v in ([9, 3, 6, 8][a], [4, 9, 7, 2][b], [5, 8, 3, 9][c]))),
    ('Die Summe der Eignungen von Alpha und Gamma muss mindestens 15 sein.', lambda a, b, c: [9, 3, 6, 8][a] + [5, 8, 3, 9][c] >= 15),
    ('Genau zwei Projekte muessen insgesamt Labor nutzen, unabhaengig von der Woche.', lambda a, b, c: sum(v < 2 for v in (a, b, c)) == 2),
    ('Hoechstens ein Projekt darf Labor pro Woche nutzen.', lambda a, b, c: sum(v == 0 for v in (a, b, c)) <= 1 and sum(v == 1 for v in (a, b, c)) <= 1),
    ('(Alpha muss Labor erhalten oder Beta muss Auto erhalten) und Gamma muss Eignung mindestens 8 haben.',
     lambda a, b, c: (a < 2 or b >= 2) and [5, 8, 3, 9][c] >= 8),
    ('Nicht (Alpha muss Labor erhalten und Beta muss Auto erhalten).', lambda a, b, c: not (a < 2 and b >= 2)),
    ('If Alpha uses Labor, Beta must be before Alpha.', lambda a, b, c: a >= 2 or b % 2 < a % 2),
    ('Alpha must not use Labor.', lambda a, b, c: a >= 2),
    ('Alpha must have suitability at least 8.', lambda a, b, c: [9, 3, 6, 8][a] >= 8),
    ('Eine Zuteilung von Labor KW 31 an Alpha setzt voraus, dass Beta zeitlich vor Alpha eingeplant ist.', lambda a, b, c: a != 1 or b % 2 < a % 2),
    ('Alpha erhaelt Labor genau dann, wenn Beta Auto erhaelt.', lambda a, b, c: (a < 2) == (b >= 2)),
    ('Entweder Alpha muss Labor erhalten oder Beta muss Auto erhalten, aber nicht beide.', lambda a, b, c: (a < 2) != (b >= 2)),
    ('Alpha darf weder Labor KW 30 noch Auto KW 31 erhalten.', lambda a, b, c: a not in (0, 3)),
    ('Alpha muss vor Beta stattfinden und Gamma muss nach Beta stattfinden.', lambda a, b, c: a % 2 < b % 2 and c % 2 > b % 2),
])
def test_full_production_translation_matches_every_assignment(question, predicate):
    data = scenario()
    before = deepcopy(data)
    plan = rule_dialog.prepare_requirement(question, data)
    assert plan['clarification'] is None, plan
    rule = rule_dialog.translate_parts(plan, data)
    allowed = [list(values) for values in product(range(4), repeat=3) if predicate(*values)]
    assert compare_rule(data, rule, allowed)['equivalent'] is True
    assert data == before


@pytest.mark.parametrize('question', [
    'Alpha darf Labor erhalten.',
    'Alpha darf vor Beta stattfinden.',
    'Alpha und Beta duerfen in derselben Woche stattfinden.',
    'Alpha muss Labor nicht erhalten.',
    'Alpha muss nicht vor Beta stattfinden.',
    'Alpha und Beta muessen nicht in derselben Woche stattfinden.',
    'Alpha muss Labor erhalten und Beta muss Auto erhalten oder Gamma muss Labor erhalten.',
    'Wenn Alpha vor Beta stattfindet, muss Gamma vorher stattfinden.',
    'Genau zwei Projekte muessen Labor nutzen.',
    '@p0@ muss Labor erhalten.',
])
def test_ambiguous_meaning_never_becomes_a_rule(question):
    plan = rule_dialog.prepare_requirement(question, scenario())
    assert plan['clarification']
    assert plan['parts'] == []


def test_names_with_connectives_and_overlapping_names_remain_atomic():
    data = scenario()
    data['participants'][0]['name'] = 'Forschung und Entwicklung'
    data['participants'][1]['name'] = 'Forschung'
    data['resources'][0]['name'] = 'Labor oder Fahrzeug'
    plan = rule_dialog.prepare_requirement('Forschung und Entwicklung muss Labor oder Fahrzeug erhalten.', data)
    rule = rule_dialog.translate_parts(plan, data)
    assert rule['expression'] == {'op': 'assigned', 'project': 'Forschung und Entwicklung', 'resources': ['Labor oder Fahrzeug']}


def test_unicode_alias_collision_requires_renaming():
    data = scenario()
    data['participants'][0]['name'] = 'Prüfung'
    data['participants'][1]['name'] = 'Pruefung'
    assert semantic_constraint('Prüfung muss Labor erhalten', data)['clarification']


def test_same_week_number_in_multiple_years_requires_year():
    data = scenario()
    data['resources'] = [{'name': 'Labor 2027', 'platform': 'Labor', 'date': '2027-03-22', 'week_index': 0, 'capacity': 1},
                         {'name': 'Labor 2028', 'platform': 'Labor', 'date': '2028-03-20', 'week_index': 1, 'capacity': 1}]
    data['participants'] = [{'name': 'Alpha', 'preferences': [8, 8]}]
    assert semantic_constraint('Alpha muss Labor in KW 12 erhalten', data)['clarification']
    result = semantic_constraint('Alpha muss Labor in KW 12/2028 erhalten', data)
    assert result['expression']['resources'] == ['Labor 2028']


def test_scope_answer_does_not_erase_original_rule():
    data = scenario()
    question = 'Genau zwei Projekte muessen Labor nutzen.'
    first = rule_dialog.prepare_requirement(question, data)
    answered = rule_dialog.prepare_requirement(question, data, [{'question': first['clarification'], 'answer': 'Insgesamt im Planungshorizont'}])
    rule = rule_dialog.translate_parts(answered, data)
    assert rule['expression']['op'] == 'eq'
    assert rule['expression']['right']['value'] == 2
    assert rule['expression']['left']['resources'] == ['Labor KW 30', 'Labor KW 31']


def test_api_proposes_without_applying_recognized_nested_rule():
    data = scenario()
    before = deepcopy(data)
    result = chat.propose_constraint('Wenn Alpha Labor KW 31 erhaelt, muss Beta vorher stattfinden und Gamma mindestens Eignung 8 erhalten.', data)
    assert result['status'] == 'proposal'
    assert result['rule']['expression']['op'] == 'implies'
    assert result['feasible']
    assert data == before


def test_no_partial_translation_of_trailing_unsupported_text():
    assert semantic_constraint('Alpha muss Labor erhalten und ausserdem drei neue Labore bauen', scenario()) is None
