"""Local, editable domain context for constraint translation."""
import json
import os
import tempfile
from pathlib import Path
from threading import Lock
from .storage import existing_or_data

_lock = Lock()


def knowledge_path():
    return Path(os.environ.get("SOCIALCOP_KNOWLEDGE_PATH", existing_or_data("domain-knowledge.json")))


def validate_knowledge(value):
    if not isinstance(value, dict) or set(value) != {"text"} or not isinstance(value["text"], str):
        raise ValueError("Wissen muss ein Objekt mit einem Textfeld sein.")
    if len(value["text"]) > 12000:
        raise ValueError("Das Domaenenwissen darf hoechstens 12000 Zeichen enthalten.")
    return {"text": value["text"]}


def read_knowledge():
    path = knowledge_path()
    with _lock:
        if not path.exists():
            return {"text": ""}
        try:
            return validate_knowledge(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Domaenenwissen konnte nicht gelesen werden.") from exc


def write_knowledge(value):
    value = validate_knowledge(value)
    path = knowledge_path()
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        name = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                name = stream.name
                json.dump(value, stream, ensure_ascii=False)
            os.replace(name, path)
        finally:
            if name and os.path.exists(name):
                os.unlink(name)
    return value
