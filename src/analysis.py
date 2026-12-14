import math
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from load_data import get_project_root, load_battles

BERLIN_LAT = 52.52
BERLIN_LON = 13.40


def count_total_rows(records: list[dict]) -> int:
    return len(records)


def calculate_mean_latitude(records: list[dict]) -> float:
    lats = [row["lat"] for row in records if row["lat"] is not None]
    return sum(lats) / len(lats) if lats else 0.0


def find_leading_categories(records: list[dict]) -> tuple[tuple[str, int], tuple[str, int]]:
    combatants = Counter(row["combatant"] for row in records if row["combatant"] != "Unknown")
    theaters = Counter(row["theater"] for row in records if row["theater"] != "Unknown")
    top_combatant = combatants.most_common(1)[0] if combatants else ("None", 0)
    top_theater = theaters.most_common(1)[0] if theaters else ("None", 0)
    return top_combatant, top_theater


def analyze_by_year(records: list[dict]) -> dict[int, int]:
    years = Counter(row["year"] for row in records if row["year"] is not None)
    return dict(sorted(years.items()))


def compare_two_countries(records: list[dict], country_a: str, country_b: str) -> dict:
    def get_stats(country: str) -> dict:
        subset = [
            r for r in records
            if r["combatant"] == country or r["combatant2"] == country
        ]
        lats = [r["lat"] for r in subset if r["lat"] is not None]
        mean_lat = sum(lats) / len(lats) if lats else 0.0
        return {"count": len(subset), "mean_lat": mean_lat}

    return {
        country_a: get_stats(country_a),
        country_b: get_stats(country_b),
    }


def calculate_distance_from_berlin(lat: float, lon: float) -> float:
    d_lat = (lat - BERLIN_LAT) * 111.0
    d_lon = (lon - BERLIN_LON) * 111.0 * math.cos(math.radians(BERLIN_LAT))
    return math.hypot(d_lat, d_lon)


def analyze_distances(records: list[dict]) -> tuple[list[float], float]:
    distances = [
        calculate_distance_from_berlin(r["lat"], r["lon"])
        for r in records
        if r["lat"] is not None and r["lon"] is not None
    ]
    mean_dist = sum(distances) / len(distances) if distances else 0.0
    return distances, mean_dist


def run_numpy_analysis(records: list[dict]) -> list[str]:
    valid_coords = [
        [r["lat"], r["lon"]]
        for r in records
        if r["lat"] is not None and r["lon"] is not None
    ]

    latitudes = np.array([row[0] for row in valid_coords], dtype=float)
    above_mean_count = int(np.sum(latitudes > latitudes.mean()))

    coords_table = np.array(valid_coords, dtype=float)
    first_three_rows = coords_table[:3, :2]

    lines = [
        "",
        "=== РАСЧЁТЫ В NUMPY ===",
        "1. Одномерный массив широты (Lat):",
        f"   - Форма массива (shape): {latitudes.shape}",
        f"   - Среднее значение (mean): {latitudes.mean():.4f}",
        f"   - Максимальное значение (max): {latitudes.max():.4f}",
        f"   - Количество сражений севернее средней широты (> mean): {above_mean_count}",
        "2. Двумерный массив координат (Lat, Long):",
        f"   - Форма таблицы (shape): {coords_table.shape}",
        f"   - Срез первых 3 строк и 2 столбцов:\n{first_three_rows}",
    ]
    return lines


def build_charts(records: list[dict], charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Линейный график: динамика сражений по годам
    yearly = analyze_by_year(records)
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(list(yearly.keys()), list(yearly.values()), marker="o", linewidth=2, color="#1f77b4")
    ax1.set_title("Динамика количества сражений по годам (1756–1764)")
    ax1.set_xlabel("Год")
    ax1.set_ylabel("Количество сражений")
    ax1.grid(True, linestyle="--", alpha=0.6)
    fig1.tight_layout()
    fig1.savefig(charts_dir / "01_battles_by_year.png", dpi=150)
    plt.close(fig1)

    # 2. Столбчатая диаграмма: сражения по театрам военных действий (ось Y с нуля)
    theaters = Counter(r["theater"] for r in records if r["theater"] != "Unknown").most_common()
    labels = [t[0] for t in theaters]
    counts = [t[1] for t in theaters]
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.bar(labels, counts, color="#2ca02c")
    ax2.set_ylim(bottom=0)
    ax2.set_title("Количество сражений по театрам военных действий")
    ax2.set_xlabel("Театр военных действий (код)")
    ax2.set_ylabel("Количество сражений")
    fig2.tight_layout()
    fig2.savefig(charts_dir / "02_battles_by_theater.png", dpi=150)
    plt.close(fig2)

    # 3. Гистограмма: распределение удалённости сражений от Берлина
    distances, _ = analyze_distances(records)
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    ax3.hist(distances, bins=15, color="#ff7f0e", edgecolor="black")
    ax3.set_title("Распределение расстояний от сражений до Берлина")
    ax3.set_xlabel("Расстояние от Берлина (км)")
    ax3.set_ylabel("Количество сражений")
    fig3.tight_layout()
    fig3.savefig(charts_dir / "03_distance_histogram.png", dpi=150)
    plt.close(fig3)

    # 4. Точечный график (scatter): география координат (долгота и широта)
    lons = [r["lon"] for r in records if r["lat"] is not None and r["lon"] is not None]
    lats = [r["lat"] for r in records if r["lat"] is not None and r["lon"] is not None]
    fig4, ax4 = plt.subplots(figsize=(8, 5))
    ax4.scatter(lons, lats, alpha=0.7, color="#d62728", edgecolors="black")
    ax4.set_title("Географическое распределение сражений (Долгота и Широта)")
    ax4.set_xlabel("Долгота (Long)")
    ax4.set_ylabel("Широта (Lat)")
    ax4.grid(True, linestyle="--", alpha=0.5)
    fig4.tight_layout()
    fig4.savefig(charts_dir / "04_coords_scatter.png", dpi=150)
    plt.close(fig4)


def save_answers(lines: list[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, mode="w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def run_full_analysis() -> list[dict]:
    records = load_battles()

    total = count_total_rows(records)
    mean_lat = calculate_mean_latitude(records)
    top_combatant, top_theater = find_leading_categories(records)
    yearly_counts = analyze_by_year(records)
    comparison = compare_two_countries(records, "Prussia", "France")
    _, mean_distance = analyze_distances(records)

    report_lines = [
        "=== БАЗОВЫЙ АНАЛИЗ СРАЖЕНИЙ СЕМИЛЕТНЕЙ ВОЙНЫ (1756–1763) ===",
        f"1. Общее количество прочитанных строк: {total}",
        f"2. Средняя широта (Lat) всех сражений: {mean_lat:.2f}° с.ш.",
        f"3. Категория-лидер (основная сторона): {top_combatant[0]} ({top_combatant[1]} сражений)",
        f"   Театр военных действий-лидер: {top_theater[0]} ({top_theater[1]} сражений)",
        "4. Динамика количества сражений по годам:",
    ]
    for year, count in yearly_counts.items():
        report_lines.append(f"   - {year} год: {count} сражений")

    p_stats = comparison["Prussia"]
    f_stats = comparison["France"]
    report_lines.extend([
        "5. Сравнение двух держав (участие в сражениях):",
        f"   - Prussia: {p_stats['count']} сражений (средняя широта: {p_stats['mean_lat']:.2f}°)",
        f"   - France:  {f_stats['count']} сражений (средняя широта: {f_stats['mean_lat']:.2f}°)",
        f"6. Вычисляемый показатель (расстояние от Берлина по Lat и Long):",
        f"   - Среднее удаление сражений от Берлина: {mean_distance:.1f} км",
    ])

    report_lines.extend(run_numpy_analysis(records))

    root = get_project_root()
    save_answers(report_lines, root / "results" / "answers.txt")
    build_charts(records, root / "charts")
    print("\n".join(report_lines))
    print("\nГрафики успешно сохранены в папку charts/!")
    return records


if __name__ == "__main__":
    run_full_analysis()
