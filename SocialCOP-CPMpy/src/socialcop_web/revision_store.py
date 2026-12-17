"""Persistent review records; checks are always recomputed from the current scenario."""
import hashlib
import json
import os
import re
import tempfile
import uuid
from copy import deepcopy

from . import brain
from .source_revision import _source_reference, review_revision
from .constraints import validate_rule


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def _fingerprint(value):
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def _path(identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r'[0-9a-f]{32}', identifier):
        raise ValueError('Ungueltige Pruefungskennung.')
    return brain.root() / 'reviews' / (identifier + '.json')


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            name = stream.name
            json.dump(record, stream, ensure_ascii=False, indent=2)
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def create_review(scenario, rule_index, candidate, old_source, new_source):
    if not isinstance(scenario, dict):
        raise ValueError('Ein Szenario ist erforderlich.')
    rules = scenario.get('custom_constraints', [])
    if not isinstance(rules, list) or type(rule_index) is not int or not 0 <= rule_index < len(rules):
        raise ValueError('Bitte eine vorhandene Regel auswaehlen.')
    rule = rules[rule_index]
    if not isinstance(rule, dict) or set(rule) != {'type', 'expression'} or rule['type'] != 'expression':
        raise ValueError('Nur Ausdrucksregeln koennen geprueft werden.')
    validate_rule(rule, scenario)
    validate_rule({'type': 'expression', 'expression': candidate}, scenario)
    old = _source_reference(old_source)
    new = _source_reference(new_source)
    if old['source'] == new['source']:
        raise ValueError('Alte und neue Quelle muessen unterschiedlich sein.')
    identifier = uuid.uuid4().hex
    record = {'id': identifier, 'status': 'pending', 'old_rule': deepcopy(rule),
              'candidate': deepcopy(candidate), 'old_source': dict(old_source),
              'new_source': dict(new_source), 'last_check': None,
              'notice': 'Quellenbezug und Ablösung werden vom Benutzer angegeben, nicht bewiesen.'}
    with brain.LOCK:
        _write(_path(identifier), record)
    return record


def get_review(identifier):
    with brain.LOCK:
        try:
            return json.loads(_path(identifier).read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError('Pruefung nicht gefunden oder ungueltig.') from exc


def check_review(identifier, scenario):
    if not isinstance(scenario, dict):
        raise ValueError('Ein Szenario ist erforderlich.')
    with brain.LOCK:
        record = get_review(identifier)
        rules = scenario.get('custom_constraints', [])
        if not isinstance(rules, list):
            raise ValueError('Ungueltige Regelliste.')
        indices = [i for i, rule in enumerate(rules) if rule == record['old_rule']]
        if len(indices) != 1:
            result = {'status': 'rule_missing_or_ambiguous', 'adopted': False}
        else:
            result = review_revision(scenario, indices[0], record['candidate'], record['old_source'], record['new_source'])
        record['last_check'] = {'scenario_hash': _fingerprint(scenario), 'result': result}
        _write(_path(identifier), record)
        return record
