"""Resolve explicit calendar references against dated slots, without LLM arithmetic."""
from datetime import date
import re
from .input_values import matching_names


MONTHS = {name: i for i, names in enumerate((
    'januar january', 'februar february', 'märz maerz march', 'april', 'mai may',
    'juni june', 'juli july', 'august', 'september', 'oktober october',
    'november', 'dezember december'), 1) for name in names.split()}


def _date(text):
    for pattern, order in ((r'(\d{4})-(\d{2})-(\d{2})', (0, 1, 2)),
                           (r'(\d{1,2})\.(\d{1,2})\.(\d{4})', (2, 1, 0))):
        match = re.fullmatch(pattern, text)
        if match:
            values = match.groups()
            return date(*(int(values[i]) for i in order))
    match = re.fullmatch(r'(\d{1,2})\.?\s+([a-zä]+)\s+(\d{4})', text.casefold())
    if match and match[2] in MONTHS:
        return date(int(match[3]), MONTHS[match[2]], int(match[1]))
    raise ValueError('Unrecognized date')


def calendar_constraint(question, scenario, history=()):
    for index, entry in enumerate(history):
        if 'die Regel' in entry['question'] and 'neu formulieren' in entry['question']:
            replacement = calendar_constraint(entry['answer'], scenario, history[index + 1:])
            if replacement is not None:
                return replacement
    text = ' '.join(question.split()).rstrip('.! ')
    match = re.fullmatch(
        r'(.+?)\s+(?:muss\s+)?(in der Woche (?:vom|von)|in|am|frühestens in|fruehestens in|spätestens in|spaetestens in)\s+(.+?)\s+(?:stattfinden|liegen|sein)', text, re.I)
    if not match:
        return None
    project, relation, reference = match.groups()
    relation = relation.casefold()
    # Only own calendar-shaped references; never swallow platform assignments.
    if not re.match(r'(?:KW\b|Kalenderwoche\b|\d|diese\b|nächste\b|naechste\b|übernächste\b)', reference, re.I):
        return None

    def ask(prompt, options=()):
        return {'clarification': prompt, 'options': list(options)[:3]}

    def answer(prompt):
        values = [e['answer'].strip() for e in history if e['question'] == prompt]
        return values[-1] if values else ''

    names = [p['name'] for p in scenario['participants']]
    candidates = matching_names(project, names)
    if len(candidates) != 1:
        prompt = f'Welches vorhandene Projekt meinst du mit "{project}"?'
        candidates = [n for n in names if n.casefold() == answer(prompt).casefold()]
        if len(candidates) != 1:
            return ask(prompt, names)
    project = candidates[0]
    weeks = {}
    try:
        for slot in scenario['resources']:
            iso = _date(slot.get('date', '')).isocalendar()
            weeks.setdefault((iso.year, iso.week), []).append(slot['name'])
    except (ValueError, TypeError):
        return ask('Für die Kalenderzuordnung fehlen gültige Datumsangaben an den Planungsslots. Bitte den Planungskalender ergänzen.')
    kw = re.fullmatch(r'(?:KW|Kalenderwoche)\s*(\d{1,2})(?:\s*(?:/|im Jahr|in|,)\s*(\d{4})|\s+(\d{4}))?', reference, re.I)
    ordinal = re.fullmatch(r'(\d{1,2})\.\s*Kalenderwoche(?:\s+(\d{4}))?', reference, re.I)
    try:
        if kw or ordinal:
            number = int((kw or ordinal)[1])
            year = (kw[2] or kw[3]) if kw else ordinal[2]
            if not year:
                prompt = f'Welches ISO-Kalenderjahr meinst du für KW {number:02d}?'
                year = answer(prompt)
                if not re.fullmatch(r'\d{4}', year):
                    return ask(prompt, [str(y) for y in sorted({y for y, w in weeks if w == number})])
            target = (int(year), number)
            date.fromisocalendar(*target, 1)  # Reject nonexistent KW 53.
        else:
            effective = reference
            if re.fullmatch(r'\d{1,2}\.\d{1,2}\.?|\d{1,2}\.?\s+[a-zä]+', reference, re.I):
                prompt = f'Welches Jahr meinst du für das Datum "{reference}"?'
                year = answer(prompt)
                if not re.fullmatch(r'\d{4}', year):
                    return ask(prompt, [str(y) for y in sorted({y for y, _ in weeks})])
                effective = reference.rstrip('.') + ('.' if re.match(r'\d+\.\d+', reference) else ' ') + year
            iso = _date(effective).isocalendar()
            target = (iso.year, iso.week)
    except ValueError:
        return ask(f'Die Zeitangabe "{reference}" ist nicht eindeutig oder ungültig. Bitte die Regel mit einem vollständigen Datum (z. B. 15.03.2027) oder KW und Jahr neu formulieren.')
    label = f'KW {target[1]:02d}/{target[0]}'
    if target not in weeks:
        return ask(f'{label} liegt außerhalb des vorhandenen Planungskalenders. Bitte den Kalender erweitern oder die Regel neu formulieren.')
    if relation == 'am':
        prompt = f'Das Modell plant ganze Wochen, keine einzelnen Tage. Soll "am {reference}" die Zuweisung in {label} bedeuten?'
        if answer(prompt).casefold() not in {'ja', 'ja, die ganze kalenderwoche'}:
            return ask(prompt, ['Ja, die ganze Kalenderwoche', 'Nein, ich benötige einen genauen Tag'])
    lower = relation in {'frühestens in', 'fruehestens in'}
    upper = relation in {'spätestens in', 'spaetestens in'}
    selected = [name for week, slots in weeks.items()
                if (week >= target if lower else week <= target if upper else week == target)
                for name in slots]
    canonical_relation = 'fruehestens in' if lower else 'spaetestens in' if upper else 'in'
    return {'clarification': None, 'projects': [project],
            'text': f'{project} muss {canonical_relation} {label} stattfinden',
            'expression': {'op': 'assigned', 'project': project, 'resources': selected}}
