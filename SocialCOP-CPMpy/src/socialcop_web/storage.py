"""Choose writable application data locations for installed and source use."""
import os
from pathlib import Path


def data_dir():
    if os.name == 'nt':
        return Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')) / 'SocialCOP'
    return Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local' / 'share')) / 'socialcop'


def existing_or_data(name):
    legacy = Path(__file__).resolve().parents[2] / name
    return legacy if legacy.exists() else data_dir() / name
