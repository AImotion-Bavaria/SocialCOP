"""Conservative spelling normalization; no fuzzy or substring name matching."""
import re
import unicodedata


def name_key(value):
    value = unicodedata.normalize('NFKC', value).casefold().strip(' \"\'„“”')
    for source, target in (('ä', 'ae'), ('ö', 'oe'), ('ü', 'ue'), ('ß', 'ss')):
        value = value.replace(source, target)
    return re.sub(r'[\s_‐‑–—-]+', ' ', value).strip()


def matching_names(value, names):
    # A normalized collision is always ambiguous, even if one spelling is exact.
    return [name for name in dict.fromkeys(names) if name_key(name) == name_key(value)]


NUMBER_WORDS = dict(zip(
    'null eins zwei drei vier fuenf sechs sieben acht neun zehn elf zwoelf dreizehn vierzehn fuenfzehn sechzehn siebzehn achtzehn neunzehn zwanzig'.split(), range(21)))
NUMBER_WORDS.update({'ein': 1, 'eine': 1, 'einen': 1})


def integer_value(value):
    value = name_key(value)
    if re.fullmatch(r'\d{1,4}', value):
        return int(value)
    return NUMBER_WORDS.get(value)
