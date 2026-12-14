import csv
from pathlib import Path


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_battles(filepath: Path | None = None) -> list[dict]:
    if filepath is None:
        filepath = get_project_root() / "data" / "source.csv"

    records = []
    with open(filepath, mode="r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            cleaned_row = {
                "name": (row.get("Name") or "").strip(),
                "theater": (row.get("Theater") or "Unknown").strip(),
                "date": (row.get("Date") or "").strip(),
                "year": _parse_int(row.get("Year")),
                "combatant": (row.get("Combatant") or "Unknown").strip(),
                "combatant2": (row.get("Combatant2") or "Unknown").strip(),
                "location": (row.get("State/Location of Action") or "Unknown").strip(),
                "lat": _parse_float(row.get("Lat")),
                "lon": _parse_float(row.get("Long")),
            }
            records.append(cleaned_row)

    return records


def _parse_int(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(float(value.strip()))
    except ValueError:
        return None


def _parse_float(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value.strip().replace(",", "."))
    except ValueError:
        return None


if __name__ == "__main__":
    data = load_battles()
    print(f"Успешно загружено строк: {len(data)}")
    if data:
        print("Пример первой записи:", data[0])