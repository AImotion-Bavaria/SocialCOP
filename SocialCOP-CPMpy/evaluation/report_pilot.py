"""Produce a readable descriptive report from an auditable benchmark JSONL log."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def report(source, output):
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    metadata = records[0]
    rows = [row for row in records if "method" in row]
    # Keep raw records intact; distinguish technical fallbacks from abstention.
    for row in rows:
        row["raw_outcome"] = row["outcome"]
        row["raw_success"] = row["success"]
        if row["outcome"] == "needs_clarification" and row.get("error", "").startswith("Die Regel konnte noch nicht eindeutig zerlegt werden."):
            row["outcome"] = "validation_fallback"
            row["success"] = False
    planned = len(metadata["cases"]) * len(metadata["methods"])
    unique = {(row["id"], row["method"]) for row in rows}
    complete = len(unique) == len(rows) == planned and any(row.get("record") == "summary" for row in records)
    lines = ["# Lokaler Evaluationspilot", "",
             f"Status: {'vollständig' if complete else 'UNVOLLSTÄNDIG'}; {len(rows)}/{planned} Methoden-Aufgaben-Läufe.", "",
             f"Modell: `{metadata['configuration']['model']}`. Start: {metadata['started_utc']}.",
             f"Datensatz-SHA256: `{metadata['dataset_sha256']}`.", "",
             f"Auswertungsskript-SHA256: `{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}`.", "",
             "Synthetische, noch nicht unabhängig geprüfte Referenzen. Drei Domänenvarianten desselben Allokationsmodells; keine Nutzerstudie. Die Zahlen beschreiben diesen Pilot und erlauben keine allgemeine Genauigkeitsaussage.", "",
             "## Ergebnisse", "",
             "Strikter Aufgabenerfolg berücksichtigt bei mehrdeutigen Aufgaben eine Rückfrage. Semantische Äquivalenz prüft die Bedeutung auch dann, wenn ein System diese ohne Rückfrage geraten hat. Explizite Enthaltung zählt ausschließlich bei nicht unterstützten Aufgaben als Aufgabenerfolg; fehlerhafte Ausgabe zählt nicht.", "",
             "Auswertungsregel v2: Generische Rückfragen nach fehlgeschlagener Planvalidierung zählen als Validierungs-Fallback und nicht als erfolgreiche Enthaltung. Die CSV enthält zusätzlich raw_outcome/raw_success; das JSONL bleibt unverändert. Diese Korrektur ändert keine Übersetzung oder semantische Prüfung.", "",
             "| Methode | Aufgabenerfolg / alle | Semantisch äquivalent / unterstützte | Ungültige Ausgabe | Validierungs-Fallback | Offene Rückfrage | LLM-Aufrufe | Laufzeit gesamt (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    extreme_times = [row for row in rows if row["seconds"] > 3600]
    if extreme_times:
        lines[2:2] = ["**Zeitmessung nicht als Laufzeitbenchmark verwertbar:** Mindestens ein Aufgabenlauf überschreitet eine Stunde. Die Rohzeiten bleiben erhalten; Unterbrechungs-/Zeitmessungseffekte wurden nicht bereinigt. Aus diesen Werten keine Modellgeschwindigkeit ableiten.", "",
                      *[f"- Zeit-Ausreißer: `{row['id']}` / `{row['method']}`: {row['seconds']:.1f} Sekunden." for row in extreme_times], ""]
    for method in metadata["methods"]:
        subset = [row for row in rows if row["method"] == method]
        supported = [row for row in subset if row["expectation"] != "abstain"]
        counts = Counter(row["outcome"] for row in subset)
        lines.append(f"| {method} | {sum(row['success'] for row in subset)}/{len(subset)} | {sum(row.get('intrinsic', {}).get('equivalent') is True for row in supported)}/{len(supported)} | {counts['invalid_output']} | {counts['validation_fallback']} | {counts['needs_clarification']} | {sum(len(row['calls']) for row in subset)} | {sum(row['seconds'] for row in subset):.1f} |")
    lines += ["", "Offene Rückfragen umfassen sowohl angemessene Enthaltung als auch ungelöste unterstützte Aufgaben. Ungleiche Aufrufbudgets, feste Ausführungsreihenfolge und Cache-Effekte verhindern eine kontrollierte Effizienzbewertung.", "", "## Kritische Fehler", ""]
    for method in metadata["methods"]:
        subset = [row for row in rows if row["method"] == method]
        unsupported = [row for row in subset if row["expectation"] == "abstain"]
        lines.append(f"- `{method}`: {sum(row['outcome'] == 'unsupported_accepted' for row in unsupported)}/{len(unsupported)} nicht unterstützte Anforderungen trotzdem als Regel übersetzt; {sum(row['outcome'] == 'infrastructure_error' for row in subset)} Infrastrukturfehler.")
    repeated = {}
    for row in rows:
        for call in row["calls"]:
            if call.get("response") is not None:
                repeated.setdefault(call["request_sha256"], []).append(call["response"])
    duplicates = [values for values in repeated.values() if len(values) > 1]
    lines += ["", f"Bei {sum(len(set(values)) > 1 for values in duplicates)}/{len(duplicates)} mehrfach ausgeführten identischen Anfrage-Fingerprints wurden unterschiedliche Antworttexte protokolliert. Das misst Textvariation, nicht zwingend Bedeutungsvariation. Für belastbare Vergleiche sind Wiederholungsläufe nötig."]
    lines += ["", "## Aufgabenerfolg nach Regelfamilie", "", "| Familie | " + " | ".join(metadata["methods"]) + " |",
              "|---|" + "---:|" * len(metadata["methods"])]
    for family in sorted({row["family"] for row in rows}):
        cells = []
        for method in metadata["methods"]:
            subset = [row for row in rows if row["family"] == family and row["method"] == method]
            cells.append(f"{sum(row['success'] for row in subset)}/{len(subset)}")
        lines.append(f"| {family} | " + " | ".join(cells) + " |")
    lines += ["", "## Beispiele für semantische Abweichungen", "",
              "Slotindizes beziehen sich auf den jeweiligen Datensatzfall. Ein Gegenbeispiel belegt eine Bedeutungsabweichung; erfüllbare Modelle allein wären hierfür kein ausreichender Test.", ""]
    for row in [row for row in rows if row.get("intrinsic", {}).get("equivalent") is False][:12]:
        evidence = row["intrinsic"]
        lines.append(f"- `{row['id']}` / `{row['method']}`: Zuweisung `{evidence['witness']}`; Übersetzung erlaubt: {evidence['generated_accepts']}; Referenz erlaubt: {evidence['reference_accepts']}.")
    lines += ["", "## Nächster wissenschaftlicher Schritt", "",
              "Referenzen unabhängig annotieren, methodische Komponenten einzeln und unter vergleichbaren Budgets untersuchen, danach einen neuen unabhängigen Testsatz und die im Protokoll beschriebene Nutzerstudie durchführen. Dieser Pilot ist Entwicklungsdatenmaterial und darf nach Fehleranalyse nicht als unangetasteter Testsatz bezeichnet werden.", ""]
    output.write_text("\n".join(lines), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["id", "family", "domain", "split", "method", "expectation", "outcome", "success", "raw_outcome", "raw_success", "seconds", "llm_calls", "intrinsic_equivalent", "contextual_equivalent"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row[key] for key in fields if key in row}, "llm_calls": len(row["calls"]),
                             "intrinsic_equivalent": row.get("intrinsic", {}).get("equivalent"),
                             "contextual_equivalent": row.get("contextual", {}).get("equivalent")})
    print(f"{len(rows)}/{planned} observations; complete={complete}; report={output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.source, args.output)
