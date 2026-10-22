import pytest
from socialcop_web.input_values import matching_names, integer_value
from socialcop_web.utility_input import utility_constraint
from socialcop_web.count_input import platform_count
from socialcop_web import chat, rule_dialog, flexible_input


def scenario():
    return {'participants': [{'name': 'Thermal Testing', 'preferences': [8, 6]}],
            'resources': [{'name': 'A 1', 'platform': 'Prüf-Stand', 'week_index': 0, 'capacity': 1},
                          {'name': 'A 2', 'platform': 'Prüf-Stand', 'week_index': 1, 'capacity': 1}],
            'planning': {'weeks': 2}, 'explain': False}


@pytest.mark.parametrize('value', ['THERMAL_TESTING', 'thermal-testing', '„Thermal Testing“', ' Thermal   Testing '])
def test_name_variants(value):
    assert matching_names(value, ['Thermal Testing']) == ['Thermal Testing']


@pytest.mark.parametrize('value,expected', [('fünf', 5), ('zwölf', 12), ('zwanzig', 20), ('０８', 8), ('1,5', None), ('1.000', None), ('sieben oder acht', None)])
def test_numbers(value, expected):
    assert integer_value(value) == expected


def test_no_fuzzy_guess_and_collision():
    assert matching_names('Thermal', ['Thermal Testing']) == []
    assert len(matching_names('thermal_testing', ['Thermal Testing', 'Thermal-Testing'])) == 2


@pytest.mark.parametrize('phrase', ['max. zwölf Projekte auf pruef stand wöchentlich',
    'jede Woche nicht mehr als zwölf Projekte auf Prüf-Stand'])
def test_count_variants(phrase):
    result = platform_count(phrase, scenario())
    assert result['clarification'] is None
    assert all(arg['right']['value'] == 12 for arg in result['expression']['args'])


def test_platform_collision_requires_selection():
    data = scenario()
    data['resources'][1]['platform'] = 'Prüf Stand'
    question = 'insgesamt maximal zwei Projekte auf pruef stand'
    first = platform_count(question, data)
    assert first['clarification']
    second = platform_count(question, data, [{'question': first['clarification'], 'answer': 'Prüf Stand'}])
    assert second['expression']['left']['resources'] == ['A 2']


@pytest.mark.parametrize('word,op', [('mindestens', 'ge'), ('wenigstens', 'ge'), ('höchstens', 'le'), ('genau', 'eq')])
def test_threshold_proposal_without_llm(word, op, monkeypatch):
    for module in (rule_dialog, flexible_input):
        monkeypatch.setattr(module, 'urlopen', lambda *a, **k: pytest.fail('No LLM needed'))
    result = chat.propose_constraint(f'thermal-testing braucht eine Bewertung von {word} acht Punkten', scenario())
    assert result['status'] == 'proposal'
    assert result['rule']['expression']['op'] == op
    assert result['rule']['expression']['right']['value'] == 8


@pytest.mark.parametrize('value', ['70%', '7,5', 'elf', 'sieben und höchstens acht'])
def test_no_silent_conversion_or_truncation(value):
    result = utility_constraint(f'Thermal Testing braucht eine Bewertung von mindestens {value}', scenario())
    assert result['clarification']
    assert 'expression' not in result


def test_threshold_correction():
    question = 'Thermal Testing braucht eine Bewertung von mindestens 70%'
    first = utility_constraint(question, scenario())
    result = utility_constraint(question, scenario(), [{'question': first['clarification'],
        'answer': 'Thermal Testing braucht eine Bewertung von mindestens sieben'}])
    assert result['expression']['right']['value'] == 7
