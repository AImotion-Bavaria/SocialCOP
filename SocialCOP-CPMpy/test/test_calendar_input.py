import pytest
from socialcop_web.calendar_input import calendar_constraint
from socialcop_web import chat, rule_dialog, flexible_input
from socialcop_web.solver import solve_allocation


def scenario():
    return {'participants': [{'name': 'Thermal Testing', 'preferences': [8, 8, 8]}],
            'resources': [{'name': f'A KW {11+i}', 'platform': 'A', 'capacity': 1,
                           'week_index': i, 'date': f'{15+7*i}.03.2027'} for i in range(3)],
            'planning': {'weeks': 3}, 'explain': False}


@pytest.mark.parametrize('reference', ['KW 11/2027', 'Kalenderwoche 11 2027',
    '11. Kalenderwoche 2027', 'der Woche vom 15.03.2027',
    'der Woche vom 2027-03-15', 'der Woche vom 15. März 2027',
    'der Woche vom 21. Maerz 2027'])
def test_calendar_forms_roundtrip_and_solver(reference, monkeypatch):
    for module in (rule_dialog, flexible_input):
        monkeypatch.setattr(module, 'urlopen', lambda *a, **k: pytest.fail('No LLM needed'))
    data = scenario()
    proposal = chat.propose_constraint(f'Thermal Testing muss in {reference} stattfinden', data)
    assert proposal['status'] == 'proposal'
    assert proposal['rule']['expression']['resources'] == ['A KW 11']
    result = solve_allocation(dict(data, custom_constraints=[proposal['rule']]))
    assert result['assignments'][0]['resource'] == 'A KW 11'


@pytest.mark.parametrize('reference', ['KW 11', 'der Woche vom 15.03.', 'der Woche vom 15. März'])
def test_missing_year_requires_explicit_answer(reference):
    question = f'Thermal Testing muss in {reference} stattfinden'
    first = calendar_constraint(question, scenario())
    assert first['clarification'] and 'jahr' in first['clarification'].casefold()
    result = calendar_constraint(question, scenario(), [{'question': first['clarification'], 'answer': '2027'}])
    assert result['expression']['resources'] == ['A KW 11']


def test_day_precision_requires_confirmation():
    question = 'Thermal Testing muss am 15.03.2027 stattfinden'
    first = chat.propose_constraint(question, scenario())
    assert first['status'] == 'needs_clarification'
    second = chat.propose_constraint(question, scenario(), [{'question': first['question'], 'answer': 'Ja, die ganze Kalenderwoche'}])
    assert second['rule']['expression']['resources'] == ['A KW 11']


@pytest.mark.parametrize('reference', ['KW 53/2027', 'KW 10/2027', 'der Woche vom 31.02.2027', 'nächste Woche', 'KW 11/2027 und nicht auf A'])
def test_invalid_outside_relative_and_compound_are_not_guessed(reference):
    result = calendar_constraint(f'Thermal Testing muss in {reference} stattfinden', scenario())
    assert result['clarification']
    assert 'expression' not in result


@pytest.mark.parametrize('relation,slots', [('frühestens', ['A KW 12', 'A KW 13']), ('spätestens', ['A KW 11', 'A KW 12'])])
def test_bounds(relation, slots):
    result = chat.propose_constraint(f'Thermal Testing muss {relation} in KW 12/2027 stattfinden', scenario())
    assert result['rule']['expression']['resources'] == slots


def test_iso_year_boundary_and_missing_metadata():
    data = scenario()
    data['resources'][0]['date'] = '01.01.2027'
    result = calendar_constraint('Thermal Testing muss in der Woche vom 01.01.2027 stattfinden', data)
    assert 'KW 53/2026' in result['text']
    assert result['expression']['resources'] == ['A KW 11']
    del data['resources'][1]['date']
    assert calendar_constraint(result['text'], data)['clarification']


def test_corrected_full_sentence_after_invalid_date():
    original = 'Thermal Testing muss in der Woche vom 31.02.2027 stattfinden'
    first = calendar_constraint(original, scenario())
    result = calendar_constraint(original, scenario(), [{'question': first['clarification'],
        'answer': 'Thermal Testing muss in der Woche vom 15.03.2027 stattfinden'}])
    assert result['expression']['resources'] == ['A KW 11']


@pytest.mark.parametrize('text,op', [
    ('Thermal Testing findet vor Battery Testing statt', 'lt'),
    ('Thermal Testing muss früher als Battery Testing stattfinden', 'lt'),
    ('Thermal Testing muss später als Battery Testing stattfinden', 'gt')])
def test_ordering_synonyms(text, op):
    from socialcop_web.temporal_input import week_comparison
    data = scenario()
    data['participants'].append({'name': 'Battery Testing', 'preferences': [8, 8, 8]})
    assert week_comparison(text, data)['expression']['op'] == op
