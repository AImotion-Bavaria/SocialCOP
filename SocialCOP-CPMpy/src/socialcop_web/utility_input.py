"""Deterministic integer suitability thresholds on the existing 0..10 scale."""
import re
from .input_values import integer_value, matching_names


def utility_constraint(question, scenario, history=()):
    for index, entry in enumerate(history):
        if entry['question'].startswith('Die Eignung verwendet ganze Punkte'):
            replacement = utility_constraint(entry['answer'], scenario, history[index + 1:])
            if replacement is not None:
                return replacement
    text = ' '.join(question.split()).rstrip('.! ')
    match = re.fullmatch(
        r'(.+?)\s+(?:muss|braucht|benötigt|benoetigt)\s+(?:eine\s+)?'
        r'(?:Eignung|Bewertung|Mindestbewertung)\s+(?:von\s+)?'
        r'(mindestens|wenigstens|höchstens|hoechstens|maximal|genau)\s+'
        r'(.+?)(?:\s+Punkte[n]?)?(?:\s+haben)?', text, re.I)
    if not match:
        return None
    project, comparator, raw = match.groups()
    if project.casefold().startswith('gruppe '):
        groups = scenario.get('project_groups', [])
        found = matching_names(project[7:], [group['name'] for group in groups])
        if len(found) != 1:
            return {'clarification': 'Bitte die vollständige Regel mit einem eindeutigen vorhandenen Gruppennamen formulieren.', 'options': []}
        members = next(group['projects'] for group in groups if group['name'] == found[0])
        if not members:
            return {'clarification': 'Diese Gruppe hat noch keine Projekte. Bitte zuerst Mitglieder hinzufügen.', 'options': []}
        results = [utility_constraint(f'{member} braucht eine Bewertung von {comparator} {raw}', scenario) for member in members]
        for result in results:
            if result['clarification']:
                return result
        return {'clarification': None, 'projects': members,
                'text': f'Gruppe {found[0]} braucht eine Bewertung von {comparator} {raw}',
                'expression': results[0]['expression'] if len(results) == 1 else {'op': 'and', 'args': [result['expression'] for result in results]}}
    value = integer_value(raw)
    if value is None or not 0 <= value <= 10:
        return {'clarification': f'Die Eignung verwendet ganze Punkte von 0 bis 10. Welchen Wert meinst du mit "{raw}"? Bitte die vollständige Regel mit diesem Wert neu formulieren.', 'options': []}
    names = [p['name'] for p in scenario['participants']]
    matches = matching_names(project, names)
    if len(matches) != 1:
        prompt = f'Welches vorhandene Projekt meinst du mit "{project}"?'
        answers = [e['answer'].strip() for e in history if e['question'] == prompt]
        if answers:
            matches = [n for n in names if n == answers[-1]]
        if len(matches) != 1:
            return {'clarification': prompt, 'options': (matches or names)[:3]}
    project = matches[0]
    op = 'ge' if comparator.casefold() in {'mindestens', 'wenigstens'} else 'eq' if comparator.casefold() == 'genau' else 'le'
    phrase = {'ge': 'mindestens', 'le': 'höchstens', 'eq': 'genau'}[op]
    return {'clarification': None, 'projects': [project],
            'text': f'{project} muss eine Bewertung von {phrase} {value} haben',
            'expression': {'op': op, 'left': {'op': 'utility', 'project': project},
                           'right': {'op': 'int', 'value': value}}}
