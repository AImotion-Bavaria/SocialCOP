"""Paired descriptive comparison of completed, rescored development-run CSVs."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {(row["id"], row["method"]): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("Duplicate case/method observations")
    return keyed


def compare(before_path, after_path, output):
    before, after = read(before_path), read(after_path)
    methods = list(dict.fromkeys(key[1] for key in after))
    expected = {key for key in before if key[1] in methods}
    if set(after) != expected:
        raise ValueError("Paired comparison requires exactly the same tasks for each compared method")
    lines = ["# Entwicklungsmessung: v2 gegenüber v3.1", "",
             "Dieselben 120 synthetischen Pilotaufgaben wurden erneut ausgeführt. Die Änderungen wurden anhand dieses Datensatzes entwickelt; dies ist **kein unabhängiger Test** und keine Schätzung allgemeiner Genauigkeit. Die Methoden bestehen aus mehreren gleichzeitig geänderten Komponenten. Ein einzelner Lauf erlaubt keine sichere kausale Zuordnung.", "",
             "Semantisch korrekt bedeutet gleiche erlaubte Zuweisungen wie die Referenz im endlichen Testszenario. Offene Rückfragen, fehlerhafte Ausgaben und Infrastrukturfehler bleiben im Nenner.", "",
             "| Methode | Semantisch korrekt vorher | Nachher | Neu korrekt | Nicht mehr korrekt | Nicht unterstützte Anforderungen akzeptiert: vorher → nachher |",
             "|---|---:|---:|---:|---:|---:|"]
    if any(float(row["seconds"]) > 3600 for row in after.values()):
        lines[2:2] = ["**Keine Laufzeitaussage:** Der neue Lauf enthält mindestens eine erfasste Aufgabenzeit von über einer Stunde. Es werden ausschließlich Aufgabenergebnisse verglichen, keine Geschwindigkeit.", ""]
    for method in methods:
        keys = [key for key in after if key[1] == method]
        supported = [key for key in keys if after[key]["expectation"] != "abstain"]
        yes = lambda rows, key: rows[key]["intrinsic_equivalent"] == "True"
        unsupported = lambda rows: sum(rows[key]["outcome"] == "unsupported_accepted" for key in keys)
        lines.append(f"| {method} | {sum(yes(before, key) for key in supported)}/{len(supported)} | {sum(yes(after, key) for key in supported)}/{len(supported)} | {sum(not yes(before, key) and yes(after, key) for key in supported)} | {sum(yes(before, key) and not yes(after, key) for key in supported)} | {unsupported(before)} → {unsupported(after)} |")
    lines += ["", "## Weiterhin offene Aufgaben", ""]
    for method in methods:
        families = {}
        for key, row in after.items():
            if key[1] == method:
                families.setdefault(row["family"], []).append(row["success"] == "True")
        failures = [f"{family}: {sum(values)}/{len(values)} erfolgreich" for family, values in sorted(families.items()) if not all(values)]
        lines.append(f"- **{method}:** " + "; ".join(failures) + ".")
    lines += ["", "## Änderungen", "",
              "- Eindeutige Formulierungen für gleiche/verschiedene Wochen werden anhand exakter Projektnamen direkt übersetzt.",
              "- Beispiele für genaue Anzahlen und die Richtung von 'nur wenn' ergänzt; nur zur Eingabe passende Beispiele werden ausgewählt.",
              "- Bedingte Zerlegung verlangt zwei Teile oder eine explizite Rückfrage im Ausgabeschema.",
              "- Explizit nicht unterstützte Begriffe und bestimmte unbekannte Projektnennungen führen vor der Modellabfrage zu einer Rückfrage. Das ist eine begrenzte Eingabeprüfung, kein vollständiger Nachweis der Nutzerabsicht.", "",
              "Der Zwischenschritt v3 wurde nach 53/360 Beobachtungen abgebrochen, nachdem unpassende Beispielauswahl aufgefallen war. Der Teillauf bleibt als PILOT_V3_PARTIAL dokumentiert und wird nicht als vollständiger Vergleich gewertet. Nach der Analyse dieser Entwicklungsmessung ist ein neuer, unabhängig geprüfter Testsatz erforderlich.", ""]
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.before, args.after, args.output)
