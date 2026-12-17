"""Conservative compositional grammar for allocation requirements.

Names are masked before parsing so connectives inside catalog names never become
operators. Every production consumes its entire input. Unrecognized text falls
back to structured inference; recognized ambiguities require clarification.
"""
import re
import unicodedata
from datetime import date

from .input_values import integer_value
from .temporal_input import week_comparison
from .calendar_input import calendar_constraint
from .utility_input import utility_constraint
from .count_input import platform_count


def normalized(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    for source, target in (('ä', 'ae'), ('ö', 'oe'), ('ü', 'ue'), ('ß', 'ss')):
        text = text.replace(source, target)
    return ' '.join(text.split()).strip().rstrip('.! ')


class NeedsClarification(ValueError):
    def __init__(self, question, options=()):
        super().__init__(question)
        self.options = list(options)


def comparison(op, left, value):
    return {'op': op, 'left': left, 'right': {'op': 'int', 'value': value}}


COMPARATOR = r'(mindestens|wenigstens|hoechstens|maximal|genau|mehr als|weniger als|at least|at most|exactly)'
OPS = {'mindestens': 'ge', 'wenigstens': 'ge', 'hoechstens': 'le', 'maximal': 'le',
       'genau': 'eq', 'mehr als': 'gt', 'weniger als': 'lt',
       'at least': 'ge', 'at most': 'le', 'exactly': 'eq'}
P = r'@p\d+@'
R = r'@r\d+@'
S = r'@s\d+@'


class Parser:
    def __init__(self, scenario, history):
        self.scenario = scenario
        self.history = history
        self.entities = {}
        aliases = {}
        collections = [('p', [p['name'] for p in scenario['participants']]),
                       ('s', [r['name'] for r in scenario['resources']]),
                       ('r', list(dict.fromkeys(r['platform'] for r in scenario['resources'] if r.get('platform'))))]
        for kind, names in collections:
            for index, name in enumerate(names):
                token = f'@{kind}{index}@'
                self.entities[token] = name
                aliases.setdefault(normalized(name), []).append(token)
        self.aliases = aliases
        self.pattern = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r')(?!\w)')

    def mask(self, text):
        def replace(match):
            tokens = self.aliases[match[0]]
            # Never silently choose between normalized catalog collisions.
            if len(tokens) > 1:
                raise NeedsClarification(f'Der Name "{match[0]}" ist im Katalog mehrdeutig. Bitte die Namen eindeutig machen.')
            return tokens[0]
        return self.pattern.sub(replace, normalized(text))

    def unmask(self, text):
        return re.sub(r'@[prs]\d+@', lambda m: self.entities[m[0]], text)

    def project_list(self, text):
        text = re.sub(r'^(?:die projekte|projekte|der projekte|projects)\s+', '', text)
        parts = re.split(r'\s*(?:,|\bund\b|\band\b)\s*', text)
        if parts and all(re.fullmatch(P, p) for p in parts) and len(set(parts)) == len(parts):
            return [self.entities[p] for p in parts]
        return None

    def slots(self, text):
        text = re.sub(r'^(?:auf|in|on)\s+', '', text.strip())
        if re.fullmatch(S, text):
            return [self.entities[text]]
        if re.fullmatch(R, text):
            return [r['name'] for r in self.scenario['resources'] if r.get('platform') == self.entities[text]]
        match = re.fullmatch(r'(' + R + r')\s+(?:in\s+)?(?:kw|kalenderwoche|week)\s*(\d{1,2})(?:\s*/\s*(\d{4}))?', text)
        if not match:
            return None
        platform, week, year = match.groups()
        week = int(week)
        selected, years = [], set()
        for slot in self.scenario['resources']:
            if slot.get('platform') != self.entities[platform]:
                continue
            label = re.fullmatch(r'(?:kw|kalenderwoche|week)\s*0?(\d{1,2})(?:\s*/\s*(\d{4}))?', normalized(slot.get('week_label', '')))
            slot_year = int(label[2]) if label and label[2] else None
            slot_week = int(label[1]) if label else None
            if slot.get('date'):
                try:
                    iso = date.fromisoformat(slot['date']).isocalendar()
                    slot_year, slot_week = iso.year, iso.week
                except ValueError:
                    raise NeedsClarification('Der Planungskalender enthaelt ein ungueltiges Datum. Bitte zuerst korrigieren.')
            if slot_week == week:
                if slot_year:
                    years.add(slot_year)
                if not year or slot_year == int(year):
                    selected.append(slot['name'])
        if len(years) > 1 and not year:
            raise NeedsClarification(f'Welches ISO-Kalenderjahr meinst du fuer KW {week:02d}? Bitte die vollstaendige Regel mit Jahr formulieren.')
        if not selected:
            raise NeedsClarification('Das gewuenschte Plattform-Zeitfenster fehlt im Planungskalender. Bitte die Regel mit einem vorhandenen Slot formulieren.')
        return selected

    def assignment(self, text):
        neither = re.fullmatch(r'(' + P + r') darf weder (.+?) noch (.+?) (?:erhalten|nutzen|bekommen)', text)
        if neither:
            return self.assignment(f'{neither[1]} darf {neither[2]} oder {neither[3]} nicht erhalten')
        reverse = re.fullmatch(r'die zuweisung von (.+) an (' + P + r') ist verboten', text)
        if reverse:
            slots = self.slots(reverse[1])
            return {'op': 'not', 'arg': {'op': 'assigned', 'project': self.entities[reverse[2]], 'resources': slots}} if slots else None
        imperative = re.fullmatch(r'weise (' + P + r') ausschliesslich (.+) zu', text)
        allowed = re.fullmatch(r'fuer (' + P + r') sind ausschliesslich (.+) erlaubt', text)
        if imperative or allowed:
            match = imperative or allowed
            project, selection = match.groups()
            exclusive, negative = True, False
            modal = None
        else:
            match = re.fullmatch(r'(' + P + r')\s+(?:(muss|darf|must|may)\s+)?(.+?)\s+(erhalten|bekommen|nutzen|erhaelt|bekommt|nutzt|receive|use)', text)
            if match:
                project, modal, selection, _ = match.groups()
            else:
                match = re.fullmatch(r'(' + P + r')\s+(erhaelt|bekommt|nutzt|uses|receives|liegt auf)\s+(.+)', text)
                if not match:
                    match = re.fullmatch(r'(' + P + r')\s+auf\s+(.+?)\s+(?:liegt|zugewiesen wird)', text)
                    if not match:
                        return None
                    project, selection = match.groups()
                else:
                    project, _, selection = match.groups()
                modal = None
            negative = bool(re.search(r'\bnicht\b|\bnot\b', selection))
            exclusive = bool(re.match(r'(?:nur|ausschliesslich|only)\s+', selection))
            selection = re.sub(r'^(?:nur|ausschliesslich|only)\s+', '', selection)
            selection = re.sub(r'^(?:nicht|not)\s+|\s+(?:nicht|not)$', '', selection)
        alternatives = re.split(r'\s+(?:oder|or' + (r'|und|and' if exclusive else '') + r')\s+', selection)
        slots = [self.slots(part) for part in alternatives]
        if any(value is None for value in slots):
            return None
        if modal in ('darf', 'may') and not negative and not exclusive:
            raise NeedsClarification('Ist dies eine verpflichtende Zuweisung oder nur eine Erlaubnis? Bitte "muss erhalten" oder "darf nicht erhalten" verwenden.')
        if modal in ('muss', 'must') and negative:
            raise NeedsClarification('Bedeutet "muss nicht" eine freie Wahl oder ein Verbot? Fuer ein Verbot bitte "darf nicht" verwenden.')
        expression = {'op': 'assigned', 'project': self.entities[project],
                      'resources': list(dict.fromkeys(s for group in slots for s in group))}
        return {'op': 'not', 'arg': expression} if negative else expression

    def utility(self, text):
        # Subject, quantifier and aggregate are resolved independently of the bound.
        text = re.sub(r'^zusammen muessen (.+?) eine eignungssumme', r'zusammen \1 muessen eignungssumme', text)
        text = re.sub(r'^(die summe der eignungen von .+?) muss ' + COMPARATOR + r' (\w+) sein$', r'\1 muss eignungssumme \2 \3 sein', text)
        text = re.sub(r'^die bewertung der zuweisung von (' + P + r') muss ', r'\1 muss bewertung ', text)
        text = re.sub(r'^die eignung von (' + P + r') ist ', r'\1 hat eignung ', text)
        text = re.sub(r'^fuer jedes der projekte (.+?) muss die eignung ', r'alle: \1 muessen eignung ', text)
        text = re.sub(r'^es muss unter (.+?) mindestens ein projekt mit eignung (.+?) geben$', r'eines: \1 muss eignung \2 haben', text)
        text = re.sub(r'eignung (\w+) oder mehr', r'eignung mindestens \1', text)
        match = re.fullmatch(r'(.+?)\s+(?:muss|muessen|braucht|brauchen|hat|haben|ist|must have)\s+(?:eine\s+)?(?:mindestens\s+eignung\s+(\w+)|(?:eignung|bewertung|eignungssumme)(?:\s+von)?\s+' + COMPARATOR + r'\s+(\w+))(?:\s+(?:erhalten|haben|sein|erreichen|punkte))?', text)
        if not match:
            return None
        subject, shorthand, comparator, raw = match.groups()
        value = integer_value(shorthand or raw)
        if value is None:
            return None
        aggregate = subject.startswith('zusammen ') or subject.startswith('die summe der eignungen von ')
        if not aggregate and not 0 <= value <= 10:
            raise NeedsClarification('Die Eignung verwendet ganze Punkte von 0 bis 10. Welchen Wert meinst du?')
        subject = re.sub(r'^(?:zusammen|die summe der eignungen von)\s+', '', subject)
        op = OPS[comparator] if comparator else 'ge'
        if subject.startswith(('alle: ', 'eines: ')):
            projects = self.project_list(subject.split(': ', 1)[1])
            if projects:
                return {'op': 'exists' if subject.startswith('eines: ') else 'forall', 'projects': projects,
                        'body': comparison(op, {'op': 'utility', 'project': '$project'}, value)}
        projects = self.project_list(subject)
        if aggregate and projects:
            return comparison(op, {'op': 'sum', 'args': [{'op': 'utility', 'project': p} for p in projects]}, value)
        if subject in ('alle projekte', 'jedes projekt', 'all projects', 'mindestens ein projekt'):
            projects = [p['name'] for p in self.scenario['participants']]
            return {'op': 'exists' if subject == 'mindestens ein projekt' else 'forall', 'projects': projects,
                    'body': comparison(op, {'op': 'utility', 'project': '$project'}, value)}
        if projects:
            args = [comparison(op, {'op': 'utility', 'project': p}, value) for p in projects]
            return args[0] if len(args) == 1 else {'op': 'and', 'args': args}
        return None

    def count(self, text):
        text = re.sub(r'(' + R + r')\s+(pro woche|je woche)\s+nutzen$', r'\1 nutzen \2', text)
        existing = platform_count(self.unmask(text), self.scenario, self.history)
        if existing is not None:
            if existing['clarification']:
                raise NeedsClarification(existing['clarification'], existing.get('options', []))
            return existing['expression']
        explicit = re.fullmatch(r'insgesamt duerfen ' + COMPARATOR + r' (\w+) der projekte (.+?) auf (' + R + r') zugewiesen werden,? egal in welcher woche', text)
        if explicit:
            comparator, raw, names, platform = explicit.groups()
            projects = self.project_list(names)
            value = integer_value(raw)
            if projects and value is not None:
                return comparison(OPS[comparator], {'op': 'count', 'projects': projects,
                        'resources': self.slots(platform)}, value)
            return None
        match = re.fullmatch(COMPARATOR + r'\s+(\w+)\s+projekte?\s+(?:muessen|duerfen|muss|darf)\s+(insgesamt\s+)?(' + R + r')\s+(insgesamt(?: im planungshorizont)?\s+)?nutzen(?:,?\s+(unabhaengig von der woche|pro woche|je woche))?', text)
        alternate = re.fullmatch(r'die anzahl der projekte auf (' + R + r') ueber den ganzen planungshorizont muss ' + COMPARATOR + r' (\w+) sein', text)
        if alternate:
            platform, comparator, raw = alternate.groups()
            total, weekly = True, False
        elif match:
            comparator, raw, prefix, platform, suffix, scope = match.groups()
            total = bool(prefix or suffix or scope == 'unabhaengig von der woche')
            weekly = scope in ('pro woche', 'je woche')
        else:
            return None
        value = integer_value(raw)
        if value is None:
            return None
        prompt = 'Gilt die Anzahl pro Kalenderwoche oder insgesamt im Planungshorizont?'
        if not total and not weekly:
            for entry in self.history:
                if entry['question'] != prompt:
                    continue
                answer = normalized(entry['answer'])
                total = answer in ('insgesamt', 'insgesamt im planungshorizont')
                weekly = answer in ('pro kalenderwoche', 'pro woche', 'je woche')
        if not total and not weekly:
            raise NeedsClarification(prompt, ['Pro Kalenderwoche', 'Insgesamt im Planungshorizont'])
        if total and weekly:
            raise NeedsClarification('Die Regel nennt sowohl insgesamt als auch pro Woche. Welcher Umfang soll gelten?')
        slots = [r for r in self.scenario['resources'] if r.get('platform') == self.entities[platform]]
        if weekly and any(type(r.get('week_index')) is not int for r in slots):
            raise NeedsClarification('Fuer diese Plattform fehlen Wochenangaben im Modell.')
        groups = [slots] if total else [[r for r in slots if r['week_index'] == week] for week in sorted({r['week_index'] for r in slots})]
        args = [comparison(OPS[comparator], {'op': 'count', 'projects': [p['name'] for p in self.scenario['participants']],
                'resources': [r['name'] for r in group]}, value) for group in groups]
        return args[0] if len(args) == 1 else {'op': 'and', 'args': args}

    def parse(self, text, depth=0, anchor=None):
        if depth > 8:
            return None
        text = text.strip().rstrip('.! ')
        english_assignment = re.fullmatch(r'(' + P + r') (must not|may not|must|may only|may) (?:use|receive|be assigned to) (.+)', text)
        if english_assignment:
            project, modal, selection = english_assignment.groups()
            text = f'{project} ' + ('darf nicht ' if modal in ('must not', 'may not') else 'darf nur ' if modal == 'may only' else 'darf ' if modal == 'may' else 'muss ') + selection + ' erhalten'
        english_utility = re.fullmatch(r'(.+?) must have (?:a )?(?:suitability|rating|utility)(?: of)? ' + COMPARATOR + r' (\w+)', text)
        if english_utility:
            subject, comparator, raw = english_utility.groups()
            subject = 'alle projekte' if subject == 'all projects' else subject
            text = f'{subject} muss eignung {comparator} {raw}'
        english_temporal = re.fullmatch(r'(' + P + r') (?:must )?(not )?(?:take place |be )?(before|after) (' + P + r')', text)
        if english_temporal:
            a, negative, direction, b = english_temporal.groups()
            op = ('ge' if negative else 'lt') if direction == 'before' else ('le' if negative else 'gt')
            return {'op': op, 'left': {'op': 'week', 'project': self.entities[a]},
                    'right': {'op': 'week', 'project': self.entities[b]}}
        negated = re.fullmatch(r'(?:nicht|not)\s+(\(.+\))', text)
        if negated:
            child = self.parse(negated[1], depth + 1, anchor)
            return {'op': 'not', 'arg': child} if child is not None else None
        if text.startswith('(') and text.endswith(')'):
            balance = 0
            for index, char in enumerate(text):
                balance += (char == '(') - (char == ')')
                if balance == 0 and index != len(text) - 1:
                    break
            else:
                return self.parse(text[1:-1], depth + 1, anchor)
        text = re.sub(r'^gelten beide bedingungen:\s*|^es gelten beide regeln:\s*', '', text)
        equivalence = re.fullmatch(r'(.+?)\s+(?:genau dann,? wenn|if and only if)\s+(.+)', text)
        if equivalence:
            a = self.parse(equivalence[1], depth + 1, anchor)
            b = self.parse(equivalence[2], depth + 1, anchor)
            if a is not None and b is not None:
                return {'op': 'and', 'args': [{'op': 'implies', 'if': a, 'then': b}, {'op': 'implies', 'if': b, 'then': a}]}
            return None
        exclusive = re.fullmatch(r'(?:entweder|either) (.+?) (?:oder|or) (.+?),? (?:aber nicht beide|but not both)', text)
        if exclusive:
            a = self.parse(exclusive[1], depth + 1, anchor)
            b = self.parse(exclusive[2], depth + 1, anchor)
            if a is not None and b is not None:
                return {'op': 'and', 'args': [{'op': 'or', 'args': [a, b]}, {'op': 'not', 'arg': {'op': 'and', 'args': [a, b]}}]}
            return None
        prerequisite = re.fullmatch(r'(?:eine|die) (?:zuteilung|zuweisung) von (.+?) an (' + P + r') setzt voraus,? dass (.+)', text)
        if prerequisite:
            text = f'{prerequisite[2]} {prerequisite[1]} erhalten nur, wenn {prerequisite[3]}'
        conditional = re.fullmatch(r'(wenn|falls|sofern|if)\s+(.+?),\s*(?:dann\s+|then\s+)?(.+)', text)
        only_first = re.fullmatch(r'(?:nur wenn|only if)\s+(.+?),\s*(.+)', text)
        only_last = re.fullmatch(r'(.+?)\s+nur\s+(erhalten|nutzen|bekommen),\s*wenn\s+(.+)', text)
        only_clause = re.fullmatch(r'(.+?)\s+(?:nur(?: dann)?,? wenn|only if)\s+(.+)', text)
        if conditional or only_first or only_last or only_clause:
            if conditional:
                left, right = conditional[2], conditional[3]
            elif only_first:
                right, left = only_first.groups()
                left = re.sub(r'^darf\s+(' + P + r')\s+', r'\1 ', left)
            elif only_last:
                left = re.sub(r'\bdarf\s+', '', only_last[1]) + ' ' + only_last[2]
                right = only_last[3]
            else:
                left, right = only_clause.groups()
                left = re.sub(r'\bdarf\s+', '', left)
            left = re.sub(r'^muss\s+(' + P + r')\s+', r'\1 muss ', left)
            projects = set(re.findall(P, left))
            unique = next(iter(projects)) if len(projects) == 1 else None
            # Conditional clauses have German verb-final word order.
            right = re.sub(r'^(muss|hat|findet)\s+(' + P + r')\s+', r'\2 \1 ', right)
            a, b = self.parse(left, depth + 1, anchor), self.parse(right, depth + 1, unique)
            return {'op': 'implies', 'if': a, 'then': b} if a is not None and b is not None else None
        if anchor:
            text = re.sub(r'\bvorher\b', 'vor ' + anchor, text)
            text = re.sub(r'\bnachher\b', 'nach ' + anchor, text)
        elif re.search(r'\b(?:vorher|nachher)\b', text):
            raise NeedsClarification('Auf welches Projekt bezieht sich vorher/nachher? Bitte das Vergleichsprojekt ausdruecklich nennen.')
        if re.search(r'\b(?:muss|muessen)\s+nicht\b', text):
            raise NeedsClarification('Bedeutet "muss nicht" eine freie Wahl oder ein Verbot? Bitte die verbindliche Bedingung ausdruecklich formulieren.')
        permission = re.fullmatch(P + r' (?:darf|kann) (?:vor|nach) ' + P + r' (?:stattfinden|sein|liegen)', text)
        permission = permission or re.fullmatch(P + r' und ' + P + r' duerfen in (?:derselben|der gleichen) woche stattfinden', text)
        if permission:
            raise NeedsClarification('Ist diese Reihenfolge verpflichtend oder nur erlaubt? Bitte eine verbindliche Bedingung mit "muss" oder ein Verbot mit "darf nicht" formulieren.')
        nonstrict = re.fullmatch(r'(' + P + r') muss in derselben woche wie (' + P + r') oder (spaeter|frueher) stattfinden', text)
        if nonstrict:
            return {'op': 'ge' if nonstrict[3] == 'spaeter' else 'le',
                    'left': {'op': 'week', 'project': self.entities[nonstrict[1]]},
                    'right': {'op': 'week', 'project': self.entities[nonstrict[2]]}}
        temporal = re.fullmatch(r'(' + P + r')\s+(?:(?:muss|findet|liegt)\s+)?(?:zeitlich\s+)?(vor|nach)\s+(' + P + r')(?:\s+(?:statt|stattfinden|stattfindet|liegen|eingeplant ist))?', text)
        if temporal:
            return {'op': 'lt' if temporal[2] == 'vor' else 'gt',
                    'left': {'op': 'week', 'project': self.entities[temporal[1]]},
                    'right': {'op': 'week', 'project': self.entities[temporal[3]]}}
        # Atomic productions precede connective splitting: names and project/slot
        # lists may contain "und"/"oder" without denoting Boolean composition.
        for method in (self.assignment, self.utility, self.count):
            expression = method(text)
            if expression is not None:
                return expression
        atomic_text = re.sub(r'(?:kleiner|groesser) oder gleich', 'vergleich', text)
        simple_week_pair = re.fullmatch(P + r' und ' + P + r' (?:muessen|duerfen) (?:nicht )?in (?:derselben|der gleichen) woche stattfinden', text)
        compound = bool(re.search(r'[();]|\b(?:und|oder|and|or)\b', atomic_text))
        methods = (week_comparison,) if simple_week_pair else () if compound else (utility_constraint, calendar_constraint, platform_count, week_comparison)
        for method in methods:
            result = method(self.unmask(text), self.scenario, self.history)
            if result is not None:
                if result['clarification']:
                    raise NeedsClarification(result['clarification'], result.get('options', []))
                return result['expression']
        # Split only at top-level connectives. Mixed unparenthesized and/or is
        # deliberately unresolved rather than assuming a mathematical precedence.
        separators, level = [], 0
        for match in re.finditer(r'\(|\)|;|\b(?:und|oder|and|or)\b', text):
            token = match[0]
            if token == '(':
                level += 1
            elif token == ')':
                level -= 1
            elif level == 0:
                separators.append((match, 'or' if token in ('oder', 'or') else 'and'))
        if level != 0:
            return None
        if separators:
            operators = {op for _, op in separators}
            if len(operators) > 1:
                # Avoid interpreting an unrecognized natural-language list as
                # Boolean logic; ask only when the clauses are complete rules.
                raise NeedsClarification('Wie sollen UND und ODER gruppiert werden? Bitte Klammern setzen oder die Bedingungen getrennt formulieren.')
            pieces, start = [], 0
            for match, _ in separators:
                pieces.append(text[start:match.start()].strip())
                start = match.end()
            pieces.append(text[start:].strip())
            args = []
            for piece in pieces:
                # Shared modal is safe only with an explicit project in each clause.
                piece = re.sub(r'^(' + P + r')\s+mindestens\s+eignung', r'\1 muss mindestens eignung', piece)
                expr = self.parse(piece, depth + 1, anchor)
                if expr is None:
                    return None
                args.append(expr)
            return {'op': separators[0][1], 'args': args}
        return None


def semantic_constraint(question, scenario, history=()):
    """Return a complete translation, an explicit clarification, or no match.

    Daily models have different assignment/utility semantics; their existing
    dedicated validation remains responsible for translation.
    """
    if scenario.get('planning', {}).get('mode') == 'daily':
        return None
    if re.search(r'@[prs]\d+@', question, re.I):
        return {'clarification': 'Bitte vorhandene Projektnamen und Slotnamen verwenden.', 'options': []}
    parser = Parser(scenario, history)
    try:
        expression = parser.parse(parser.mask(question))
    except NeedsClarification as exc:
        return {'clarification': str(exc), 'options': exc.options}
    if expression is None:
        return None
    return {'expression': expression, 'clarification': None, 'options': [],
            'text': question, 'projects': [p['name'] for p in scenario['participants']]}


def validate_grounding(question, scenario, expression, history=()):
    """Reject unrequested actors after type validation, before proposing an LLM rule.

    This is a conservative entity check, not a proof of natural-language meaning.
    Collective language may intentionally reference actors not individually named.
    """
    parser = Parser(scenario, history)
    source = parser.mask(question + ' ' + ' '.join(entry['answer'] for entry in history))
    collective = re.search(r'\b(?:alle|jedes|jeder|beide|anderen|andere|projekte|projects|all|each|every|any|anzahl)\b', source)
    mentioned = {parser.entities[token] for token in re.findall(P, source)}
    for group in scenario.get('project_groups', []):
        if re.search(r'(?<!\w)' + re.escape(normalized(group['name'])) + r'(?!\w)', source):
            mentioned.update(group['projects'])
    referenced = set()

    def visit(node):
        if isinstance(node, dict):
            if isinstance(node.get('project'), str) and node['project'] != '$project':
                referenced.add(node['project'])
            if isinstance(node.get('projects'), list):
                referenced.update(node['projects'])
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(expression)
    if not collective and referenced - mentioned:
        raise ValueError('Die Uebersetzung verwendet nicht angeforderte Projekte: ' + ', '.join(sorted(referenced - mentioned)) + '. Nur ausdruecklich genannte Projekte verwenden oder konkret nachfragen.')
