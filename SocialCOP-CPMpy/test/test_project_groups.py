import pytest
from socialcop_web.chat import propose_constraint
from socialcop_web.solver import build_model
from test_input_values import scenario


def test_group_threshold_compiles_for_members():
    data = scenario()
    data['project_groups'] = [{'name': 'Antrieb', 'projects': ['Thermal Testing']}]
    proposal = propose_constraint('Gruppe Antrieb braucht eine Bewertung von mindestens sieben Punkten', data)
    assert proposal['status'] == 'needs_clarification'
    proposal = propose_constraint('Gruppe Antrieb braucht eine Bewertung von mindestens sieben Punkten', data,
        [{'question': proposal['question'], 'answer': proposal['options'][0]}])
    assert proposal['status'] == 'proposal'
    assert proposal['rule']['projects'] == ['Thermal Testing']
    assert proposal['rule']['value'] == 7
    assert proposal['rule']['scope'] == 'dynamic'


@pytest.mark.parametrize('groups', [
    [{'name':'Team','projects':['Unknown']}],
    [{'name':'Team','projects':['Thermal Testing','Thermal Testing']}],
    [{'name':'Team','projects':[]},{'name':'team','projects':[]}],
    [{'name':'Team','projects':[{}]}]])
def test_invalid_groups_rejected(groups):
    with pytest.raises(ValueError):
        build_model(dict(scenario(), project_groups=groups))


def test_empty_group_requests_members():
    data = dict(scenario(), project_groups=[{'name':'Antrieb','projects':[]}])
    assert propose_constraint('Gruppe Antrieb braucht eine Bewertung von mindestens sieben Punkten', data)['status'] == 'needs_clarification'
