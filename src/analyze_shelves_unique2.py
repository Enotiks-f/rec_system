"""
analyze_shelves_unique.py

Вариант скрипта БЕЗ повторов тайтлов между подборками.
Каждый тайтл попадает ровно в одну подборку (приоритет: Карусель → Top 10 → Hot).
При нехватке кандидатов пороги автоматически снижаются, редактор получает пометку.

Использование:
    python analyze_shelves_unique.py

Скрипт сканирует директорию data/ на наличие пар файлов:
    Titles-{app}-{lang}.csv  +  CTR-{app}-{lang}.csv

Зависимости:
    pip install pandas
"""
import numpy as np
import re
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Optional

# ─── Настройки ────────────────────────────────────────────────────────────────

DATA_DIR   = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"

# Минимальные пороги (стандартные)
MIN_CAROUSEL_IMPRESSIONS = 100
MIN_FEED_IMPRESSIONS     = 20
MIN_VIEWS_TOP10          = 50
MIN_VIEWS_SMALL_SAMPLE   = 30
CTR_FEED_ANOMALY_THRESHOLD = 50

# Пониженные пороги (применяются если стандартных кандидатов не хватает)
MIN_CAROUSEL_IMPRESSIONS_LOW = 30
MIN_FEED_IMPRESSIONS_LOW     = 5
MIN_VIEWS_TOP10_LOW          = 20

# Минимально допустимое число кандидатов прежде чем снижать пороги
MIN_CANDIDATES_CAROUSEL = 8
MIN_CANDIDATES_TOP10    = 8
MIN_CANDIDATES_HOT      = 8

# Веса формул
CAROUSEL_WEIGHTS = {"ctr_carousel": 0.35, "views": 0.25, "depth": 0.20, "bwr": 0.20}
TOP10_WEIGHTS    = {"views": 0.40, "total_time": 0.30, "depth": 0.20, "bwr": 0.10}
HOT_WEIGHTS      = {"ctr_feed": 0.35, "source_feed": 0.25, "bwr": 0.25, "views": 0.15}

# Количество кандидатов в каждую подборку
N_CAROUSEL = 15
N_TOP10    = 15
N_HOT      = 20
N_RATING   = 20

# Веса BASE_SCORE для рейтингов
RATING_WEIGHTS = {
    "ctr_feed":     0.30,
    "ctr_carousel": 0.20,
    "views":        0.20,
    "bwr":          0.15,
    "depth":        0.10,
    "source_feed":  0.05,
}

# Штраф за долгую ротацию
ROTATION_PENALTY = {4: 0.85, 6: 0.70}
FRESHNESS_BOOST  = 1.15

BOSS_KEYWORDS = ["босс", "директор", "миллиардер", "начальник", "ceo", "шеф"]
CLASSIC_KEYWORDS = [
    "броненосец", "волга", "весёлые ребята", "садко", "цирк", "свинарка",
    "подкидыш", "тимур", "белый клык", "небесный тихоход", "шофер",
    "каменный цветок", "дети капитана"
]

# ─── Утилиты ─────────────────────────────────────────────────────────────────
#нормализует значения в диапазон 0 → 1
# def minmax_norm(series: pd.Series) -> pd.Series:
#     series = np.log1p(series)                # 1. log
#     q1, q99 = series.quantile([0.01, 0.99])
#     series = series.clip(q1, q99)            # 2. clip
#     return (series - series.min()) / (series.max() - series.min())

def minmax_norm(series):
    series = np.log1p(series)              # 1. сглаживание
    q1, q99 = series.quantile([0.01, 0.99])
    series = series.clip(q1, q99)          # 2. обрезка
    return (series - series.min()) / (series.max() - series.min())

import numpy as np

def robust_minmax(series: pd.Series) -> pd.Series:
    # 1. log (убираем перекос)
    series = np.log1p(series)

    # 2. robust scaling
    median = series.median()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1 if q3 != q1 else 1

    scaled = (series - median) / iqr

    # 3. clip (ограничиваем выбросы)
    scaled = scaled.clip(-3, 3)

    # 4. minmax (возвращаем в 0..1)
    mn, mx = scaled.min(), scaled.max()
    if mx == mn:
        return pd.Series([0.0] * len(series), index=series.index)

    return (scaled - mn) / (mx - mn)


def flag_classic(title: str) -> bool:
    return any(kw in title.lower() for kw in CLASSIC_KEYWORDS)


def flag_boss(title: str) -> bool:
    return any(kw in title.lower() for kw in BOSS_KEYWORDS)


def md_table(df: pd.DataFrame, columns: list) -> str:
    subset = df[columns].copy()
    header = "| " + " | ".join(columns) + " |"
    sep    = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows   = []
    for _, row in subset.iterrows():
        cells = []
        for c in columns:
            v = row[c]
            cells.append(f"{v:.2f}" if isinstance(v, float) else str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


# ─── Загрузка и мёрж данных ──────────────────────────────────────────────────

def load_and_merge(titles_path: Path, ctr_path: Optional[Path]) -> pd.DataFrame:
    titles = pd.read_csv(titles_path)
    col_map_titles = {
        "Тайтл": "title",
        "Количество просмотров": "views",
        "Общее время (ч.)": "total_time",
        "Binge-Watch Rate": "bwr",
        "Средняя глубина просмотра тайтла (%)": "depth",
        "Источник: Лента (%)": "source_feed",
    }
    titles = titles.rename(columns={k: v for k, v in col_map_titles.items() if k in titles.columns})
    titles = titles[titles["title"].notna() & (titles["title"].str.strip() != "")]
    for col in ["views", "total_time", "bwr", "depth", "source_feed"]:
        if col in titles.columns:
            titles[col] = pd.to_numeric(titles[col], errors="coerce").fillna(0)

    if ctr_path is None or not ctr_path.exists():
        titles["ctr_carousel"] = 0.0
        titles["ctr_feed"]     = 0.0
        titles["carousel_impressions"] = 0
        titles["feed_impressions"]     = 0
        return titles

    ctr = pd.read_csv(ctr_path)
    col_map_ctr = {
        "Тайтл": "title",
        "Карусель (%)": "ctr_carousel",
        "Лента (%)": "ctr_feed",
        "Кол-во показов в карусели": "carousel_impressions",
        "Кол-во показов в ленте": "feed_impressions",
    }
    ctr = ctr.rename(columns={k: v for k, v in col_map_ctr.items() if k in ctr.columns})
    ctr = ctr[ctr["title"].notna() & (ctr["title"].str.strip() != "")]
    for col in ["ctr_carousel", "ctr_feed", "carousel_impressions", "feed_impressions"]:
        if col in ctr.columns:
            ctr[col] = pd.to_numeric(ctr[col], errors="coerce").fillna(0)

    df = titles.merge(ctr[["title", "ctr_carousel", "ctr_feed",
                             "carousel_impressions", "feed_impressions"]],
                      on="title", how="left")
    for col in ["ctr_carousel", "ctr_feed", "carousel_impressions", "feed_impressions"]:
        df[col] = df.get(col, pd.Series(0.0, index=df.index)).fillna(0)
    return df


# ─── Определение аномалий и флагов ──────────────────────────────────────────

def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["anomaly_ctr_feed"] = df["ctr_feed"] > CTR_FEED_ANOMALY_THRESHOLD
    df["flag_classic"]     = df["title"].apply(flag_classic)
    df["flag_small_views"] = df["views"] < MIN_VIEWS_SMALL_SAMPLE
    return df


# ─── Расчёт скоров ───────────────────────────────────────────────────────────

def calc_scores(df: pd.DataFrame,
                carousel_imp_threshold: int = MIN_CAROUSEL_IMPRESSIONS) -> pd.DataFrame:
    #Любой скор считается по формуле core = сумма(нормализованная_метрика × вес)

    df = df.copy()
    ctr_car_eff  = df["ctr_carousel"].copy()
    ctr_car_eff[df["carousel_impressions"] < carousel_imp_threshold] = 0 #
    ctr_feed_eff = df["ctr_feed"].copy()
    ctr_feed_eff[df["anomaly_ctr_feed"]] = 0

    df["ctr_carousel_eff"] = ctr_car_eff
    df["ctr_feed_eff"]     = ctr_feed_eff

    n = {
        "views":        robust_minmax(df["views"]),
        "total_time":   robust_minmax(df["total_time"]),
        "bwr":          minmax_norm(df["bwr"]),
        "depth":        minmax_norm(df["depth"]),
        "source_feed":  minmax_norm(df["source_feed"]),
        "ctr_carousel": minmax_norm(df["ctr_carousel_eff"]),
        "ctr_feed":     minmax_norm(df["ctr_feed_eff"]),
    }

    w = CAROUSEL_WEIGHTS
    df["carousel_score"] = (
        n["ctr_carousel"] * w["ctr_carousel"] +
        n["views"]        * w["views"] +
        n["depth"]        * w["depth"] +
        n["bwr"]          * w["bwr"]
    )
    w = TOP10_WEIGHTS
    df["top10_score"] = (
        n["views"]      * w["views"] +
        n["total_time"] * w["total_time"] +
        n["depth"]      * w["depth"] +
        n["bwr"]        * w["bwr"]
    )
    w = HOT_WEIGHTS
    df["hot_score"] = (
        n["ctr_feed"]    * w["ctr_feed"] +
        n["source_feed"] * w["source_feed"] +
        n["bwr"]         * w["bwr"] +
        n["views"]       * w["views"]
    )
    return df


# ─── Расчёт рейтингов ────────────────────────────────────────────────────────

def calc_ratings(df: pd.DataFrame, app: str, lang: str, history: dict) -> pd.DataFrame:
    df = df.copy()
    ctr_feed_eff = df["ctr_feed"].copy()
    ctr_feed_eff[df["anomaly_ctr_feed"]] = 0

    n = {
        "ctr_feed":     minmax_norm(ctr_feed_eff),
        "ctr_carousel": minmax_norm(df["ctr_carousel"]),
        "views":        minmax_norm(df["views"]),
        "bwr":          minmax_norm(df["bwr"]),
        "depth":        minmax_norm(df["depth"]),
        "source_feed":  minmax_norm(df["source_feed"]),
    }
    w = RATING_WEIGHTS
    df["base_score"] = (
        n["ctr_feed"]     * w["ctr_feed"] +
        n["ctr_carousel"] * w["ctr_carousel"] +
        n["views"]        * w["views"] +
        n["bwr"]          * w["bwr"] +
        n["depth"]        * w["depth"] +
        n["source_feed"]  * w["source_feed"]
    )

    key  = f"{app}-{lang}"
    runs = history.get(key, [])

    def runs_in_tops(title: str) -> int:
        count = 0
        for run in reversed(runs):
            if title in run.get("carousel", []) or title in run.get("hot", []):
                count += 1
            else:
                break
        return count

    def ever_in_tops(title: str) -> bool:
        return any(
            title in run.get("carousel", []) or
            title in run.get("hot", []) or
            title in run.get("top10", [])
            for run in runs
        )

    def rotation_penalty(title: str) -> float:
        n_r = runs_in_tops(title)
        if n_r >= 6: return ROTATION_PENALTY[6]
        if n_r >= 4: return ROTATION_PENALTY[4]
        return 1.0

    def freshness_boost(title: str) -> float:
        return 1.0 if ever_in_tops(title) else FRESHNESS_BOOST

    df["rotation_penalty"] = df["title"].apply(rotation_penalty)
    df["freshness_boost"]  = df["title"].apply(freshness_boost)
    df["rating_score"]     = df["base_score"] * df["rotation_penalty"] * df["freshness_boost"]
    df["rating"]           = (df["rating_score"] * 100).round().astype(int).clip(1, 100)
    return df


# ─── Формирование примечаний ─────────────────────────────────────────────────

def build_note(row: pd.Series, shelf: str,
               lowered_carousel: bool = False,
               lowered_feed: bool = False,
               lowered_views: bool = False) -> str:
    notes = []
    if row.get("anomaly_ctr_feed") and shelf in ("hot", "carousel"):
        notes.append("⚠️ CTR Ленты аномален")
    if row.get("flag_small_views"):
        notes.append("⚠️ Малая выборка")
    if row.get("flag_classic"):
        notes.append("📽 Классика — проверить релевантность")
    if shelf == "carousel" and lowered_carousel:
        notes.append("📉 Пониженный порог показов")
    if shelf == "hot" and lowered_feed:
        notes.append("📉 Пониженный порог показов в ленте")
    if shelf == "top10" and lowered_views:
        notes.append("📉 Пониженный порог просмотров")
    return "; ".join(notes) if notes else ""


# ─── Сборка уникальных подборок (без повторов) ───────────────────────────────

def build_unique_shelves(df: pd.DataFrame) -> dict:
    """
    Формирует три подборки без пересечений.
    Приоритет: Карусель → Top 10 → Hot.
    Возвращает словарь с DataFrames и флагами снижения порогов.
    """
    used: set = set() #Здесь собираются все тайтлы которые уже использованы.
    result = {}

    df = df.copy()

    # ── Подготовка ─────────────────────────────────────────────

    # защита от аномалий
    df = df[~df["anomaly_ctr_feed"]].copy()

    # медианы для фильтра качества
    depth_median = df["depth"].median()
    bwr_median   = df["bwr"].median()

    # ── 🎠 КАРУСЕЛЬ ────────────────────────────────────────────

    carousel_candidates = df[
        (df["carousel_impressions"] >= MIN_CAROUSEL_IMPRESSIONS) &
        (df["depth"] >= depth_median) &
        (df["bwr"] >= bwr_median)
    ].copy()

    # сортировка: сначала CTR, потом depth
    carousel_candidates = carousel_candidates.sort_values(
        ["ctr_carousel", "depth"], ascending=False
    )

    carousel_df = carousel_candidates.head(N_CAROUSEL).reset_index(drop=True)
    carousel_df.index += 1

    used.update(carousel_df["title"].tolist())

    result["carousel"] = carousel_df

    # ── 🔝 TOP 10 ─────────────────────────────────────────────

    top_candidates = df[
        (~df["title"].isin(used)) &
        (df["views"] > 0)
    ].copy()

    top_candidates = top_candidates.sort_values(
        "views", ascending=False
    )

    top10_df = top_candidates.head(N_TOP10).reset_index(drop=True)
    top10_df.index += 1

    used.update(top10_df["title"].tolist())

    result["top10"] = top10_df

    # ── 🔥 HOT ────────────────────────────────────────────────

    hot_candidates = df[
        (~df["title"].isin(used)) &
        (df["ctr_feed"] > 0) &
        (df["ctr_feed"] < CTR_FEED_ANOMALY_THRESHOLD) &
        (df["feed_impressions"] >= MIN_FEED_IMPRESSIONS)
    ].copy()

    # ключевое улучшение: CTR × log(views)
    hot_candidates["hot_score_v2"] = (
        hot_candidates["ctr_feed"] *
        np.log1p(hot_candidates["views"])
    )

    hot_candidates = hot_candidates.sort_values(
        "hot_score_v2", ascending=False
    )

    hot_df = hot_candidates.head(N_HOT).reset_index(drop=True)
    hot_df.index += 1

    result["hot"] = hot_df
    result["df_scored"] = df

    return result


# ─── История ротации ─────────────────────────────────────────────────────────

HISTORY_FILE = Path(__file__).parent / "output" / "history.json"


def load_history() -> dict:
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_history(history: dict, app: str, lang: str, today: str,
                 carousel_titles: list, top10_titles: list, hot_titles: list,
                 rating_titles: list, rating_values: list) -> None:
    key = f"{app}-{lang}"
    if key not in history:
        history[key] = []
    history[key].append({
        "date": today,
        "carousel": carousel_titles,
        "top10": top10_titles,
        "hot": hot_titles,
        "ratings": dict(zip(rating_titles, rating_values)),
    })
    history[key] = history[key][-12:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def weeks_in_carousel(title: str, app: str, lang: str, history: dict) -> int:
    key  = f"{app}-{lang}"
    runs = history.get(key, [])
    count = 0
    for run in reversed(runs):
        if title in run.get("carousel", []):
            count += 1
        else:
            break
    return count


# ─── Генерация MD-секции ──────────────────────────────────────────────────────

def generate_md_section(df_raw: pd.DataFrame, app: str, lang: str,
                         has_ctr: bool, history: Optional[dict] = None) -> tuple:
    df = detect_anomalies(df_raw)
    anomalies = df[df["anomaly_ctr_feed"]].copy()

    shelves = build_unique_shelves(df)
    carousel_df      = shelves["carousel"]
    top10_df         = shelves["top10"]
    hot_df           = shelves["hot"]
    lowered_carousel = shelves["lowered_carousel"]
    lowered_top10    = shelves["lowered_top10"]
    lowered_hot      = shelves["lowered_hot"]
    df_scored        = shelves["df_scored"]

    lines = []
    lines.append(f"## {app} / {lang}\n")

    if not has_ctr:
        lines.append("> ⚠️ Файл CTR не найден. Доступен только Top 10. "
                     f"Для Карусели и Hot требуется файл `CTR-{app}-{lang}.csv`.\n")

    # Предупреждение о пониженных порогах вверху секции
    lowered_warnings = []
    if lowered_carousel:
        lowered_warnings.append(
            f"Карусель: порог показов снижен с {MIN_CAROUSEL_IMPRESSIONS} до "
            f"{MIN_CAROUSEL_IMPRESSIONS_LOW} — недостаточно кандидатов по стандартным критериям"
        )
    if lowered_top10:
        lowered_warnings.append(
            f"Top 10: порог просмотров снижен с {MIN_VIEWS_TOP10} до "
            f"{MIN_VIEWS_TOP10_LOW}"
        )
    if lowered_hot:
        lowered_warnings.append(
            f"Hot: порог показов в ленте снижен с {MIN_FEED_IMPRESSIONS} до "
            f"{MIN_FEED_IMPRESSIONS_LOW}"
        )
    if lowered_warnings:
        lines.append("> **📉 Пониженные пороги:**")
        for w in lowered_warnings:
            lines.append(f"> - {w}")
        lines.append("> Тайтлы с пониженными порогами отмечены `📉` в колонке Примечание.\n")

    # ── КАРУСЕЛЬ ─────────────────────────────────────────────────────────────
    lines.append("### Карусель — 15 кандидатов (редактор выбирает 10)\n")

    boss_count = sum(carousel_df["title"].apply(flag_boss))
    if boss_count > 3:
        lines.append(f"> ⚠️ Жанровая концентрация: {boss_count} тайтлов «босс/романтика» "
                     "— рекомендуется оставить не более 3\n")

    rows_car = []
    for i, row in carousel_df.iterrows():
        weeks = weeks_in_carousel(row["title"], app, lang, history or {})
        rotation_note = f"♻️ {weeks} зап. подряд — ротация?" if weeks >= 4 else ""
        lowered_flag  = lowered_carousel and (
            row["carousel_impressions"] < MIN_CAROUSEL_IMPRESSIONS
        )
        note = "; ".join(p for p in [
            build_note(row, "carousel", lowered_carousel=lowered_flag),
            rotation_note
        ] if p)
        rows_car.append({
            "#": i,
            "Тайтл": row["title"],
            "CTR Кар.": f"{row['ctr_carousel']:.2f}%",
            "Просмотры": int(row["views"]),
            "Глубина %": f"{row['depth']:.1f}%",
            "BWR": f"{row['bwr']:.1f}",
            "Score": f"{row['carousel_score']:.2f}",
            "Примечание": note,
        })
    lines.append(md_table(pd.DataFrame(rows_car),
                          ["#", "Тайтл", "CTR Кар.", "Просмотры",
                           "Глубина %", "BWR", "Score", "Примечание"]))
    lines.append("")

    # ── TOP 10 ───────────────────────────────────────────────────────────────
    lines.append("### Top 10 — 15 кандидатов (редактор выбирает 10)\n")

    rows_top = []
    for i, row in top10_df.iterrows():
        lowered_flag = lowered_top10 and (row["views"] < MIN_VIEWS_TOP10)
        note = build_note(row, "top10", lowered_views=lowered_flag)
        rows_top.append({
            "#": i,
            "Тайтл": row["title"],
            "Просмотры": int(row["views"]),
            "Время ч.": f"{row['total_time']:.1f}",
            "Глубина %": f"{row['depth']:.1f}%",
            "BWR": f"{row['bwr']:.1f}",
            "Score": f"{row['top10_score']:.2f}",
            "Примечание": note,
        })
    lines.append(md_table(pd.DataFrame(rows_top),
                          ["#", "Тайтл", "Просмотры", "Время ч.",
                           "Глубина %", "BWR", "Score", "Примечание"]))
    lines.append("")

    # ── HOT ──────────────────────────────────────────────────────────────────
    lines.append("### Hot — 20 кандидатов (редактор выбирает 15)\n")

    if hot_df.empty:
        lines.append("> Недостаточно данных для формирования Hot. "
                     "Требуется файл CTR с данными по показам в Ленте.\n")
    else:
        rows_hot = []
        for i, row in hot_df.iterrows():
            lowered_flag = lowered_hot and (row["feed_impressions"] < MIN_FEED_IMPRESSIONS)
            note = build_note(row, "hot", lowered_feed=lowered_flag)
            rows_hot.append({
                "#": i,
                "Тайтл": row["title"],
                "CTR Ленты": f"{row['ctr_feed']:.2f}%",
                "Ист. Лента %": f"{row['source_feed']:.1f}%",
                "BWR": f"{row['bwr']:.1f}",
                "Просмотры": int(row["views"]),
                "Score": f"{row['hot_score']:.2f}",
                "Примечание": note,
            })
        lines.append(md_table(pd.DataFrame(rows_hot),
                              ["#", "Тайтл", "CTR Ленты", "Ист. Лента %",
                               "BWR", "Просмотры", "Score", "Примечание"]))
        lines.append("")

    # ── РЕЙТИНГИ ─────────────────────────────────────────────────────────────
    lines.append("### Рекомендуемые рейтинги (Лента + Карусель)\n")
    lines.append("> Рейтинги выставляются редактором в Админ-панели. "
                 "Алгоритм рекомендует значения 1–100. "
                 "Финальные числа редактор может скорректировать вручную.\n")

    df_rated       = calc_ratings(df_scored, app, lang, history or {})
    df_rated_clean = df_rated[~df_rated["anomaly_ctr_feed"]].copy()
    rating_df = (df_rated_clean
                 .sort_values("rating_score", ascending=False)
                 .head(N_RATING)
                 .reset_index(drop=True))
    rating_df.index += 1

    rows_rating = []
    for i, row in rating_df.iterrows():
        note_parts = []
        if row["rotation_penalty"] < 1.0:
            pct    = int((1 - row["rotation_penalty"]) * 100)
            n_runs = sum(
                1 for run in (history or {}).get(f"{app}-{lang}", [])
                if row["title"] in run.get("carousel", []) or
                   row["title"] in run.get("hot", [])
            )
            note_parts.append(f"♻️ -{pct}% штраф ({n_runs} зап. в топах)")
        if row["freshness_boost"] > 1.0:
            note_parts.append("🆕 +15% буст (новинка)")
        if row.get("flag_small_views"):
            note_parts.append("⚠️ Малая выборка")
        rows_rating.append({
            "#": i,
            "Тайтл": row["title"],
            "Рейтинг": int(row["rating"]),
            "Base": f"{row['base_score']:.2f}",
            "Примечание": "; ".join(note_parts),
        })
    lines.append(md_table(pd.DataFrame(rows_rating),
                          ["#", "Тайтл", "Рейтинг", "Base", "Примечание"]))
    lines.append("")

    # ── NEW ───────────────────────────────────────────────────────────────────
    lines.append("### New\n")
    lines.append("> Подборка формируется редактором вручную по дате публикации. Алгоритм её не затрагивает.")
    lines.append("> Тайтл из New может одновременно стоять в Карусели, Top 10 или Hot — редактор решает самостоятельно.")
    lines.append("")

    # ── ИСКЛЮЧЁННЫЕ ──────────────────────────────────────────────────────────
    if not anomalies.empty:
        lines.append("### Исключённые тайтлы\n")
        rows_excl = []
        for _, row in anomalies.iterrows():
            rows_excl.append({
                "Тайтл": row["title"],
                "CTR Ленты": f"{row['ctr_feed']:.2f}%",
                "Причина": f"CTR Ленты > {CTR_FEED_ANOMALY_THRESHOLD}% — вероятно нет трейлера",
            })
        lines.append(md_table(pd.DataFrame(rows_excl), ["Тайтл", "CTR Ленты", "Причина"]))
        lines.append("")

    lines.append("---\n")
    return (
        "\n".join(lines),
        list(carousel_df["title"]),
        list(top10_df["title"]),
        list(hot_df["title"]) if not hot_df.empty else [],
        list(rating_df["title"]),
        list(rating_df["rating"].astype(int)),
    )


# ─── Сканирование data/ ───────────────────────────────────────────────────────

def find_file_pairs(data_dir: Path) -> list[dict]:
    pairs   = {}
    pattern = re.compile(r"^(Titles|CTR)-(.+)-(.+)\.csv$", re.IGNORECASE)
    for f in data_dir.glob("*.csv"):
        m = pattern.match(f.name)
        if not m:
            continue
        ftype, app, lang = m.group(1).lower(), m.group(2), m.group(3)
        key = (app, lang)
        if key not in pairs:
            pairs[key] = {"app": app, "lang": lang, "titles": None, "ctr": None}
        if ftype == "titles":
            pairs[key]["titles"] = f
        elif ftype == "ctr":
            pairs[key]["ctr"] = f
    return [v for v in pairs.values() if v["titles"] is not None]


# ─── Точка входа ─────────────────────────────────────────────────────────────

def run():
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    pairs = find_file_pairs(DATA_DIR)
    if not pairs:
        print(f"[!] Файлы не найдены в {DATA_DIR}.")
        print("    Убедитесь что файлы названы по шаблону: Titles-{app}-{lang}.csv")
        return

    today       = datetime.now().strftime("%Y-%m-%d")
    output_path = OUTPUT_DIR / f"recommendations_unique_{today}.md"
    history     = load_history()

    sections = []
    sections.append(f"# Рекомендации подборок (уникальные) — {today}\n")
    sections.append(
        "_Сгенерировано автоматически. Каждый тайтл — только в одной подборке. "
        "Финальный отбор за редактором. "
        "Алгоритм: Algorithm_Shelves_Kinolenta_v1.md_\n"
    )
    sections.append("---\n")

    for pair in sorted(pairs, key=lambda x: (x["app"], x["lang"])):
        app, lang = pair["app"], pair["lang"]
        has_ctr   = pair["ctr"] is not None

        print(f"[→] Обрабатываю: {app} / {lang} "
              f"({'с CTR' if has_ctr else 'без CTR'})")

        df = load_and_merge(pair["titles"], pair["ctr"] if has_ctr else None)
        section, carousel_titles, top10_titles, hot_titles, rating_titles, rating_values = \
            generate_md_section(df, app, lang, has_ctr, history)
        sections.append(section)
        save_history(history, app, lang, today,
                     carousel_titles, top10_titles, hot_titles,
                     rating_titles, rating_values)

    output_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"\n[✓] Готово: {output_path}")


if __name__ == "__main__":
    run()
