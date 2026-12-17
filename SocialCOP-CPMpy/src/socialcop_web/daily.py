"""Repeated allocation: exactly one assignment per participant and calendar day."""
from datetime import date

from cpmpy import boolvar, intvar
from socialcop_cpmpy.social import envy_free_constraints
from .constraints import compile_rules


def day_slots(payload):
    planning = payload.get('planning', {})
    if not isinstance(planning, dict):
        raise ValueError('Die Zeitplanung muss ein Objekt sein.')
    if planning.get('mode') != 'daily':
        return None
    days = planning.get('days')
    if not isinstance(days, list) or not 1 <= len(days) <= 12:
        raise ValueError('Tagesplanung braucht 1 bis 12 eindeutige ISO-Daten.')
    try:
        if any(not isinstance(day, str) or date.fromisoformat(day).isoformat() != day for day in days):
            raise ValueError()
    except (ValueError, TypeError):
        raise ValueError('Planungstage muessen gueltige ISO-Daten sein (YYYY-MM-DD).') from None
    if len(set(days)) != len(days):
        raise ValueError('Planungstage duerfen nicht doppelt vorkommen.')
    count = len(days) * len(payload['participants'])
    objective = payload.get('objective', 'utilitarian')
    # OR-Tools integer objectives have a signed 64-bit range. Reject unsupported
    # encodings explicitly instead of silently substituting another objective.
    if objective == 'nash' and 10 ** count > 2 ** 62:
        raise ValueError('Nash im Tagesmodus unterstuetzt hoechstens 18 Person-Tage; bitte ein anderes Ziel waehlen.')
    if objective == 'leximin' and count * sum((count + 1) ** k for k in range(10)) > 2 ** 62:
        raise ValueError('Zu viele Person-Tage fuer die exakte Leximin-Kodierung; bitte ein anderes Ziel waehlen.')
    resources = payload['resources']
    names = [p['name'] for p in payload['participants']]
    if len(set(names)) != len(names) or len({r['name'] for r in resources}) != len(resources):
        raise ValueError('Tagesplanung braucht eindeutige Teilnehmer- und Ressourcennamen.')
    if any(r.get('day') not in days for r in resources):
        raise ValueError('Jede Tagesressource braucht einen bekannten Planungstag.')
    slots = {day: [j for j, r in enumerate(resources) if r['day'] == day] for day in days}
    if any(not indices for indices in slots.values()):
        raise ValueError('Jeder Planungstag braucht mindestens eine Ressource.')
    return slots


def build_daily(payload, group_type):
    slots = day_slots(payload)
    people, resources = payload['participants'], payload['resources']
    assigned = boolvar(shape=(len(people), len(resources)), name='assigned')
    groups, utilities, shares = [], [], []
    minimum = payload.get('minimum_utility', 0)
    if type(minimum) is not int or not 0 <= minimum <= 10:
        raise ValueError('Die Mindestzufriedenheit muss zwischen 0 und 10 liegen.')
    for day, indices in slots.items():
        daily_shares = [[sum(people[i]['preferences'][j] * assigned[k, j] for j in indices)
                         for k in range(len(people))] for i in range(len(people))]
        shares.extend(daily_shares)
        for i, person in enumerate(people):
            groups.append(group_type(f'assignment:{i}:{day}',
                f'{person["name"]} muss am {day} genau eine Ressource erhalten.',
                (sum(assigned[i, j] for j in indices) == 1,)))
            utility = intvar(0, 10, name=f'daily_utility_{day}_{i}')
            groups.append(group_type(f'utility:{i}:{day}',
                f'Tagesbewertung von {person["name"]} am {day}.', (utility == daily_shares[i][i],)))
            utilities.append(utility)
            if minimum:
                groups.append(group_type(f'minimum-utility:{i}:{day}',
                    f'{person["name"]}: Mindesteignung {minimum} am {day}.', (utility >= minimum,)))
        if payload.get('envy_free', False):
            groups.append(group_type(f'envy-free:{day}', f'Neidfreiheit am {day}.',
                                     tuple(envy_free_constraints(daily_shares))))
    for j, resource in enumerate(resources):
        groups.append(group_type(f'capacity:{j}', f'{resource["name"]}: Kapazitaet {resource["capacity"]}.',
                                 (sum(assigned[:, j]) <= resource['capacity'],)))
        for i, person in enumerate(people):
            if person['preferences'][j] == 0:
                groups.append(group_type(f'compatibility:{i}:{j}',
                    f'{person["name"]} kann {resource["name"]} nicht erhalten.', (assigned[i, j] == 0,)))
    for index, lock in enumerate(payload.get('locks', [])):
        i, j = lock.get('participant'), lock.get('resource')
        if type(i) is not int or type(j) is not int or not 0 <= i < len(people) or not 0 <= j < len(resources):
            raise ValueError('Fixierte Tageszuweisung verweist auf einen unbekannten Eintrag.')
        groups.append(group_type(f'lock:{index}', f'{people[i]["name"]} ist auf {resources[j]["name"]} fixiert.',
                                 (assigned[i, j] == 1,)))
    groups.extend(group_type(*rule) for rule in compile_rules(payload, assigned))
    return assigned, utilities, shares, groups


def daily_result(payload, matrix, metric_values, groups):
    slots = day_slots(payload)
    people, resources = payload['participants'], payload['resources']
    assignments, values, envy = [], [], []
    totals = {p['name']: 0 for p in people}
    proportional = 0
    for day, indices in slots.items():
        chosen = [next(j for j in indices if matrix[i][j]) for i in range(len(people))]
        for i, person in enumerate(people):
            j = chosen[i]
            utility = person['preferences'][j]
            totals[person['name']] += utility
            values.append(utility)
            proportional += utility >= sum(person['preferences'][j] for j in indices) / len(people)
            assignments.append({'participant': person['name'], 'resource': resources[j]['name'],
                                'day': day, 'utility': utility, 'explanation': '', 'alternatives': []})
            for k, other in enumerate(people):
                difference = person['preferences'][chosen[k]] - utility
                if i != k and difference > 0:
                    envy.append({'from': person['name'], 'to': other['name'], 'day': day, 'difference': difference})
    return {'status': 'optimal', 'assignments': assignments,
            'metrics': {**metric_values(values), 'envy_pairs': len(envy),
                        'proportional': proportional, 'proportional_total': len(values)},
            'metric_scope': 'participant_day', 'participant_totals': totals, 'envy': envy,
            'applied_constraints': [{'id': g.key, 'description': g.description}
                                    for g in groups if g.key.startswith('custom:')],
            'resource_loads': [{'resource': r['name'], 'day': r['day'],
                                'used': sum(row[j] for row in matrix), 'capacity': r['capacity']}
                               for j, r in enumerate(resources)]}
