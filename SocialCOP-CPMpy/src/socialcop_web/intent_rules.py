"""Persistent, declarative user choices, resolved anew against each scenario.

Only two bounded rule families are supported. No generated code is executed.
An unresolved count may run only after a fresh proof of contextual equivalence.
"""
from copy import deepcopy
import time
from .count_input import OPTIONS, _parse, platform_count
from .utility_input import utility_constraint

GROUP_OPTIONS = ['Alle aktuellen und zukünftigen Gruppenmitglieder', 'Nur die jetzigen Gruppenmitglieder']
DEFER = 'Bedeutung offen speichern und bei Änderungen erneut prüfen'


class IntentReviewRequired(ValueError):
    def __init__(self, reviews):
        self.reviews = reviews
        super().__init__('Eine gespeicherte Regelabsicht muss erneut geklärt werden.')


def resolve_intent(rule, payload):
    if not isinstance(rule, dict) or rule.get('type') != 'intent':
        raise ValueError('Ungültige Regelabsicht.')
    if rule.get('kind') == 'group_utility':
        if payload.get('planning', {}).get('mode') == 'daily':
            raise ValueError('Gespeicherte Gruppen-Mindestbewertungen brauchen im Tagesmodus eine ausdrueckliche Tagesbindung. Bitte individuelle Mindestbewertungen verwenden.')
        if set(rule) != {'type', 'kind', 'group', 'scope', 'projects', 'op', 'value'}:
            raise ValueError('Ungültige Felder der Gruppenregel.')
        if rule['scope'] not in ('dynamic', 'snapshot') or rule['op'] not in ('ge', 'le', 'eq') or type(rule['value']) is not int or not 0 <= rule['value'] <= 10:
            raise ValueError('Ungültiger Geltungsbereich oder Bewertungswert.')
        if not isinstance(rule['group'], str) or not isinstance(rule['projects'], list) or any(not isinstance(p, str) for p in rule['projects']) or len(set(rule['projects'])) != len(rule['projects']):
            raise ValueError('Ungültige Gruppenreferenz.')
        if rule['scope'] == 'dynamic':
            groups = [g for g in payload.get('project_groups', []) if g['name'] == rule['group']]
            if len(groups) != 1:
                raise ValueError(f'Die dauerhaft gebundene Gruppe "{rule["group"]}" fehlt. Bitte die Regel ausdrücklich ändern oder entfernen.')
            members = groups[0]['projects']
        else:
            members = rule['projects']
        names = [p['name'] for p in payload['participants']]
        if not members or any(names.count(p) != 1 for p in members):
            raise ValueError('Die Gruppenregel hat keine oder nicht mehr vorhandene Mitglieder. Bitte ausdrücklich überprüfen.')
        args = [{'op': rule['op'], 'left': {'op': 'utility', 'project': p}, 'right': {'op': 'int', 'value': rule['value']}} for p in members]
        return {'type': 'expression', 'expression': args[0] if len(args) == 1 else {'op': 'and', 'args': args}}
    if rule.get('kind') == 'platform_count':
        if set(rule) != {'type', 'kind', 'platform', 'scope', 'limit'} or rule['scope'] not in ('weekly', 'total', 'unresolved'):
            raise ValueError('Ungültige Zählregel.')
        if not isinstance(rule['platform'], str) or type(rule['limit']) is not int or not 0 <= rule['limit'] <= 9999:
            raise ValueError('Ungültige Plattform oder Höchstzahl.')
        slots = [r for r in payload['resources'] if r.get('platform') == rule['platform']]
        if not slots or any(type(r.get('week_index')) is not int for r in slots):
            raise ValueError('Die Plattform der gespeicherten Regel fehlt oder hat keine Wochenangaben.')
        groups = [slots] if rule['scope'] == 'total' else [[r for r in slots if r['week_index'] == week] for week in sorted({r['week_index'] for r in slots})]
        args = [{'op': 'le', 'left': {'op': 'count', 'projects': [p['name'] for p in payload['participants']], 'resources': [r['name'] for r in group]}, 'right': {'op': 'int', 'value': rule['limit']}} for group in groups]
        return {'type': 'expression', 'expression': args[0] if len(args) == 1 else {'op': 'and', 'args': args}}
    raise ValueError('Unbekannte Regelabsicht.')


def describe_intent(rule):
    if rule['kind'] == 'group_utility':
        scope = 'dauerhaft für alle jeweiligen Mitglieder' if rule['scope'] == 'dynamic' else 'nur für: ' + ', '.join(rule['projects'])
        op = {'ge': 'mindestens', 'le': 'höchstens', 'eq': 'genau'}[rule['op']]
        return f'Gruppe {rule["group"]}: {op} {rule["value"]} Punkte; {scope}.'
    scope = {'weekly': OPTIONS[0], 'total': OPTIONS[1], 'unresolved': 'Zeitumfang ungeklärt; erneute Prüfung bei jeder Berechnung'}[rule['scope']]
    return f'{scope}: höchstens {rule["limit"]} Projekte auf {rule["platform"]}; einschließlich neu ergänzter Projekte.'


def propose_intent(question, payload, history):
    """Return None for other input, otherwise a clarification or persistent rule."""
    recognized = utility_constraint(question, payload, history)
    if recognized and not recognized['clarification'] and recognized['text'].startswith('Gruppe '):
        name = recognized['text'][7:].split(' braucht eine Bewertung von ', 1)[0]
        prompt = f'Soll die Bewertungsregel für Gruppe "{name}" auch für später hinzugefügte Mitglieder gelten?'
        answers = [h['answer'] for h in history if h['question'] == prompt]
        if not answers or answers[-1] not in GROUP_OPTIONS:
            return {'status': 'needs_clarification', 'question': prompt, 'options': GROUP_OPTIONS.copy(), 'decomposition': []}
        expression = recognized['expression']
        leaf = expression['args'][0] if expression['op'] == 'and' else expression
        return {'type': 'intent', 'kind': 'group_utility', 'group': name,
                'scope': 'dynamic' if answers[-1] == GROUP_OPTIONS[0] else 'snapshot',
                'projects': list(recognized['projects']), 'op': leaf['op'], 'value': leaf['right']['value']}
    parsed = _parse(question, payload, history)
    if not isinstance(parsed, tuple):
        return None
    number, platform, _ = parsed
    recognized = platform_count(question, payload, history)
    if recognized['clarification']:
        prompt = platform_count(question, payload)['clarification']
        if not any(h['question'] in (prompt, prompt + ' Bitte wähle eine der beiden Optionen.') and h['answer'] == DEFER for h in history):
            return None
        scope = 'unresolved'
    else:
        scope = 'weekly' if recognized['text'].startswith(OPTIONS[0]) else 'total'
    return {'type': 'intent', 'kind': 'platform_count', 'platform': platform, 'scope': scope, 'limit': number}


def review_intents(payload):
    """Compare unresolved meanings without letting another unresolved rule hide them."""
    from .scope_evidence import scope_evidence
    rules = payload.get('custom_constraints', [])
    if not isinstance(rules, list) or len(rules) > 50 or any(not isinstance(rule, dict) for rule in rules):
        raise ValueError('Höchstens 50 gültige Zusatzregeln sind erlaubt.')
    pending = [(i, r) for i, r in enumerate(rules) if r.get('type') == 'intent' and r.get('scope') == 'unresolved']
    if not pending:
        return []
    baseline = dict(payload, custom_constraints=[r for r in rules if r.get('type') != 'intent' or r.get('scope') != 'unresolved'])
    reviews = []
    deadline = time.monotonic() + 3.0
    for index, rule in pending:
        resolve_intent(rule, payload)
        question = f'Höchstens {rule["limit"]} Projekte auf {rule["platform"]}'
        evidence = scope_evidence(question, baseline, timeout=max(0.0, deadline - time.monotonic())) or {'status': 'unavailable', 'message': 'Der Zeitumfang muss ausdrücklich gewählt werden.'}
        reviews.append({'index': index, 'rule': deepcopy(rule), 'question': question,
                        'options': OPTIONS.copy(), **evidence})
    return reviews


def intent_effects(baseline, candidate):
    """Describe changes to the actual coverage of unchanged, confirmed rules."""
    effects = []
    old_rules = baseline.get('custom_constraints', [])
    for index, rule in enumerate(candidate.get('custom_constraints', [])):
        if rule.get('type') != 'intent' or rule not in old_rules:
            continue
        if rule['kind'] == 'group_utility':
            def members(payload):
                if rule['scope'] == 'snapshot':
                    return rule['projects']
                return next((g['projects'] for g in payload.get('project_groups', []) if g['name'] == rule['group']), [])
        else:
            def members(payload):
                return [p['name'] for p in payload['participants']]
        before, after = members(baseline), members(candidate)
        added = [p for p in after if p not in before]
        removed = [p for p in before if p not in after]
        if added or removed:
            effects.append({'index': index, 'description': describe_intent(rule), 'added': added, 'removed': removed})
    return effects
