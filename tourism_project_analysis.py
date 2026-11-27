# ==============================================================================
# УЧЕБНЫЙ ПРОЕКТ: АНАЛИЗ ДАННЫХ И ПРОВЕРКА ГИПОТЕЗ
# Бизнес-кейс: Туроператор активных туров «Тропа & Горизонт» (Южный Урал и Алтай)
# ==============================================================================
#
# СТРУКТУРА ДАТАСЕТА (1200 строк, 14 столбцов):
#   1.  region            — регион: 'Южный Урал', 'Алтай'
#   2.  segment           — сегмент туриста: 'Новичок', 'Семья с детьми', 'Продвинутый турист'
#   3.  tour_type         — тип тура (зависит от региона и сегмента)
#   4.  duration_days     — длительность тура в днях
#   5.  lead_days         — за сколько дней до старта забронирован тур
#   6.  tour_cost         — стоимость тура, руб.
#   7.  transfer          — включён ли трансфер ('Да' / 'Нет')
#   8.  repeat_booking    — повторное бронирование ('Да' / 'Нет')
#   9.  post_trip_effect  — оценка эффекта после поездки (от 1 до 10)
#   10. group_size        — размер туристической группы (от 5 до 18 человек)
#   11. margin_pct        — валовая маржинальность тура (%)
#   12. extra_spending    — дополнительные траты туриста в поездке, руб.
#   13. stress_before     — уровень стресса до поездки (от 1 до 10)
#   14. stress_after      — уровень стресса после поездки (от 1 до 10)
# ==============================================================================

import os
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

# Базовые настройки отображения и папка для сохранения результатов
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)

ALPHA = 0.05  # Уровень статистической значимости

# Все файлы сохраняются строго в ту же папку, где находится этот скрипт
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
DATASET_PATH = os.path.join(BASE_DIR, "tourism_dataset_1200.csv")
SUMMARY_PATH = os.path.join(BASE_DIR, "hypotheses_summary.csv")
os.makedirs(CHARTS_DIR, exist_ok=True)

# Цвета для графиков
REGION_COLORS = {"Южный Урал": "#2A9D8F", "Алтай": "#E76F51"}
BINARY_COLORS = {"Нет": "#E76F51", "Да": "#2A9D8F"}
SEGMENT_COLORS = {
    "Продвинутый турист": "#264653",
    "Новичок": "#457B9D",
    "Семья с детьми": "#E9A03B",
}


# ==============================================================================
# 1. ГЕНЕРАЦИЯ ДАТАСЕТА И РАЗВЕДОЧНЫЙ АНАЛИЗ (EDA)
# ==============================================================================
def generate_tourism_dataset(n_samples=1200, random_state=42):
    """Генерирует учебный датасет туроператора «Тропа & Горизонт»."""
    rng = np.random.default_rng(random_state)

    # Справочник: (регион, сегмент) -> (тип тура, мин. дней, макс. дней)
    tour_rules = {
        ("Южный Урал", "Новичок"): ("Уикенд-треккинг", 2, 4),
        ("Южный Урал", "Семья с детьми"): ("Семейный сплав и эко-тропы", 3, 5),
        ("Южный Урал", "Продвинутый турист"): ("Поход по хребтам", 5, 7),
        ("Алтай", "Новичок"): ("Обзорный авто-треккинг", 5, 7),
        ("Алтай", "Семья с детьми"): ("Семейный тур по Чуйскому тракту", 6, 8),
        ("Алтай", "Продвинутый турист"): ("Экспедиция к Белухе", 9, 13),
    }

    rows = []
    for _ in range(n_samples):
        # 1. Регион (55% Южный Урал, 45% Алтай)
        region = rng.choice(["Южный Урал", "Алтай"], p=[0.55, 0.45])

        # 2. Сегмент туриста
        seg_probs = [0.42, 0.38, 0.20] if region == "Южный Урал" else [0.30, 0.30, 0.40]
        segment = rng.choice(["Новичок", "Семья с детьми", "Продвинутый турист"], p=seg_probs)

        # 3-4. Тип тура и длительность
        tour_type, d_min, d_max = tour_rules[(region, segment)]
        duration_days = int(rng.integers(d_min, d_max + 1))

        # 5. За сколько дней бронируют тур
        if region == "Алтай":
            lead_days = int(np.clip(np.round(rng.gamma(2.5, 22.0)) + 5, 5, 180))
        else:
            lead_days = int(np.clip(np.round(rng.gamma(2.0, 8.0)) + 2, 1, 75))

        # 6. Трансфер
        p_transfer = 0.65 if region == "Алтай" else 0.52
        if segment == "Семья с детьми":
            p_transfer += 0.14
        elif segment == "Продвинутый турист":
            p_transfer -= 0.18
        transfer = "Да" if rng.random() < np.clip(p_transfer, 0.05, 0.95) else "Нет"

        # 7. Стоимость тура
        daily_rate = rng.normal(11500, 1300) if region == "Алтай" else rng.normal(7200, 900)
        transfer_fee = (6000 if region == "Алтай" else 2500) if transfer == "Да" else 0
        tour_cost = max(10000, int(round((daily_rate * duration_days + transfer_fee) / 500) * 500))

        # 8. Размер группы
        group_size = int(
            rng.integers(5, 13) if segment == "Продвинутый турист" else rng.integers(6, 19)
        )

        # 9. Валовая маржинальность тура (%)
        if region == "Южный Урал":
            margin_pct = round(float(np.clip(rng.normal(34.5, 3.8), 18.0, 48.0)), 1)
        else:
            margin_pct = round(float(np.clip(rng.normal(26.8, 5.6), 12.0, 44.0)), 1)

        # 10. Дополнительные траты в поездке (руб.)
        if segment == "Семья с детьми":
            extra_raw = rng.gamma(3.2, 2600) + 1500
        elif segment == "Новичок":
            extra_raw = rng.gamma(2.4, 1800) + 800
        else:
            extra_raw = rng.gamma(1.8, 1100) + 400
        extra_spending = int(round(extra_raw / 100) * 100)

        # 11-12. Стресс до и после поездки (шкала 1-10)
        stress_mean = 6.9 if segment == "Продвинутый турист" else 7.7
        stress_before = int(np.clip(np.round(rng.normal(stress_mean, 1.2)), 2, 10))

        stress_drop = 3.8 - 0.18 * max(0, group_size - 10)
        if transfer == "Нет" and segment in ("Новичок", "Семья с детьми"):
            stress_drop -= 0.8
        stress_after = int(np.clip(np.round(stress_before - rng.normal(stress_drop, 1.0)), 1, 10))

        # 13. Оценка эффекта после поездки (шкала 1-10)
        base_effect = 9.0
        base_effect -= 0.36 * max(0, group_size - 10)
        if segment == "Продвинутый турист":
            base_effect -= 0.7
        if transfer == "Нет" and segment in ("Новичок", "Семья с детьми"):
            base_effect -= 0.9
        if region == "Алтай":
            base_effect += 0.3
        base_effect += 0.12 * ((stress_before - stress_after) - 3.0)
        post_trip_effect = int(np.clip(np.round(rng.normal(base_effect, 0.95)), 1, 10))

        # 14. Повторное бронирование ('Да' / 'Нет')
        p_repeat = 0.22
        if segment in ("Новичок", "Семья с детьми"):
            p_repeat += 0.32 if transfer == "Да" else -0.04
        else:
            p_repeat += 0.12 + (0.02 if transfer == "Да" else 0.0)
        if region == "Южный Урал":
            p_repeat += 0.12
        if post_trip_effect >= 8:
            p_repeat += 0.08
        repeat_booking = "Да" if rng.random() < np.clip(p_repeat, 0.05, 0.92) else "Нет"

        rows.append(
            {
                "region": region,
                "segment": segment,
                "tour_type": tour_type,
                "duration_days": duration_days,
                "lead_days": lead_days,
                "tour_cost": tour_cost,
                "transfer": transfer,
                "repeat_booking": repeat_booking,
                "post_trip_effect": post_trip_effect,
                "group_size": group_size,
                "margin_pct": margin_pct,
                "extra_spending": extra_spending,
                "stress_before": stress_before,
                "stress_after": stress_after,
            }
        )

    return pd.DataFrame(rows)


print("=" * 90)
print("РАЗДЕЛ 1. ПОДГОТОВКА ДАННЫХ И РАЗВЕДОЧНЫЙ АНАЛИЗ (EDA)")
print("=" * 90)

# Генерация и сохранение датасета
df = generate_tourism_dataset(n_samples=1200, random_state=42)
df.to_csv(DATASET_PATH, index=False, encoding="utf-8-sig")

print(f"Датасет сохранён в '{DATASET_PATH}' ({df.shape[0]} строк, {df.shape[1]} столбцов).")
print(f"Пропуски: {df.isna().sum().sum()} | Полные дубликаты: {df.duplicated().sum()}")

# Добавляем вспомогательные столбцы для анализа гипотез
df["repeat_flag"] = (df["repeat_booking"] == "Да").astype(int)
df["repeat_pct"] = df["repeat_flag"] * 100
df["stress_reduction"] = df["stress_before"] - df["stress_after"]

# Описательные статистики числовых столбцов
num_cols = [
    "duration_days",
    "lead_days",
    "tour_cost",
    "group_size",
    "margin_pct",
    "extra_spending",
    "stress_before",
    "stress_after",
    "post_trip_effect",
]

eda_table = pd.DataFrame(
    {
        "Среднее": df[num_cols].mean(),
        "Ст. откл. (SD)": df[num_cols].std(),
        "Медиана": df[num_cols].median(),
        "IQR (Q3-Q1)": df[num_cols].quantile(0.75) - df[num_cols].quantile(0.25),
        "Асимметрия": df[num_cols].skew(),
        "Мин": df[num_cols].min(),
        "Макс": df[num_cols].max(),
    }
).round(2)

print("\nОписательные статистики количественных показателей:")
print(eda_table)

# Список, в который соберём итоги по всем 7 гипотезам
summary_results = []


# ==============================================================================
# ГИПОТЕЗА №1. Влияние трансфера на повторное бронирование (хи-квадрат Пирсона)
# ==============================================================================
print("\n" + "=" * 90)
print("ГИПОТЕЗА №1. Влияние трансфера на повторное бронирование")
print("-" * 90)
print("Бизнес-вопрос: Как влияет организация трансфера на повторное бронирование?")
print("H0: Наличие трансфера и повторное бронирование статистически независимы.")
print("H1: Есть статистически значимая связь между трансфером и повторным бронированием.")
print("Критерий: хи-квадрат Пирсона (две категориальные бинарные переменные).")
print("-" * 90)

# Таблица сопряжённости БЕЗ строки/столбца All (иначе тест хи-квадрат посчитается неверно)
ct_h1 = pd.crosstab(df["transfer"], df["repeat_booking"])
chi2_h1, p_h1, dof_h1, exp_h1 = stats.chi2_contingency(ct_h1)

rbr_yes = df.loc[df["transfer"] == "Да", "repeat_flag"].mean() * 100
rbr_no = df.loc[df["transfer"] == "Нет", "repeat_flag"].mean() * 100
diff_h1 = rbr_yes - rbr_no

print("Таблица сопряжённости (фактические частоты):")
print(pd.crosstab(df["transfer"], df["repeat_booking"], margins=True))
print(f"\nПовторные бронирования (RBR): с трансфером = {rbr_yes:.1f}% | без трансфера = {rbr_no:.1f}%")
print(f"Разница: {diff_h1:+.1f} п.п. | chi2 = {chi2_h1:.2f}, df = {dof_h1}, p-value = {p_h1:.2e}")

summary_results.append(
    {
        "№": "H1",
        "Гипотеза": "Трансфер и повторное бронирование",
        "Критерий": "χ² Пирсона",
        "p-value": f"{p_h1:.2e}",
        "Эффект": f"{rbr_yes:.1f}% vs {rbr_no:.1f}% ({diff_h1:+.1f} п.п.)",
        "Итог": "Отвергаем H0" if p_h1 < ALPHA else "Не отвергаем H0",
    }
)

# Визуализация H1
plt.figure(figsize=(8, 5))
ax = sns.barplot(
    data=df,
    x="transfer",
    y="repeat_pct",
    order=["Нет", "Да"],
    palette=[BINARY_COLORS["Нет"], BINARY_COLORS["Да"]],
    errorbar=("ci", 95),
    width=0.5,
)
for i, val in enumerate([rbr_no, rbr_yes]):
    ax.text(i, val + 4, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=11)

plt.title(
    f"Гипотеза №1: Доля повторных бронирований в зависимости от трансфера\n"
    f"(χ² = {chi2_h1:.2f}, df = {dof_h1}, p-value = {p_h1:.2e})"
)
plt.xlabel("Включён ли трансфер")
plt.ylabel("Доля повторных бронирований, % (95% ДИ)")
plt.ylim(0, 75)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "h1_transfer_repeat.png"), dpi=150)
plt.show()
plt.close()

# Выводы H1
print("\n[Статистический вывод]")
print(
    f"По критерию хи-квадрат Пирсона выявлена статистически значимая связь между трансфером "
    f"и повторным бронированием (χ² = {chi2_h1:.2f}, df = {dof_h1}, p-value = {p_h1:.2e} < {ALPHA}). "
    f"Отвергаем H0: среди клиентов с трансфером повторно бронируют {rbr_yes:.1f}%, без трансфера — {rbr_no:.1f}%."
)
print("[Бизнес-вывод]")
print(
    "Организация трансфера существенно повышает лояльность клиентов (разница почти в 2 раза). "
    "Рекомендуется включать трансфер в базовые пакеты (особенно для новичков и семей с детьми) "
    "и проверять окупаемость этой меры через рост повторных продаж."
)


# ==============================================================================
# ГИПОТЕЗА №2. Маржинальность туров: Южный Урал vs Алтай (t-критерий Уэлча)
# ==============================================================================
print("\n" + "=" * 90)
print("ГИПОТЕЗА №2. Маржинальность туров: Южный Урал vs Алтай")
print("-" * 90)
print("Бизнес-вопрос: Отличается ли средняя процентная маржинальность туров на Южном Урале и Алтае?")
print("H0: Средняя маржинальность туров в двух регионах одинаковая.")
print("H1: Средняя маржинальность туров в двух регионах различается (двусторонняя).")
print("Критерий: t-критерий Уэлча (две независимые группы, числовой показатель, разные дисперсии).")
print("-" * 90)

m_ural = df.loc[df["region"] == "Южный Урал", "margin_pct"]
m_altai = df.loc[df["region"] == "Алтай", "margin_pct"]

print("Описательная статистика маржинальности (%) по регионам:")
print(df.groupby("region")["margin_pct"].agg(["count", "mean", "median", "std", "min", "max"]).round(2))

# Проверка нормальности и равенства дисперсий
_, p_norm_ural = stats.shapiro(m_ural)
_, p_norm_altai = stats.shapiro(m_altai)
_, p_lev_h2 = stats.levene(m_ural, m_altai, center="median")

# Двусторонний t-критерий Уэлча
t_h2, p_h2 = stats.ttest_ind(m_ural, m_altai, equal_var=False, alternative="two-sided")
diff_h2 = m_ural.mean() - m_altai.mean()

print(f"\nТест Шапиро — Уилка: Урал p = {p_norm_ural:.4f}, Алтай p = {p_norm_altai:.4f}")
print(f"Тест Левена (равенство дисперсий): p = {p_lev_h2:.2e} -> используем t-критерий Уэлча.")
print(f"Средняя маржа: Южный Урал = {m_ural.mean():.2f}% | Алтай = {m_altai.mean():.2f}% (разница {diff_h2:+.2f} п.п.)")
print(f"t = {t_h2:.2f}, p-value = {p_h2:.2e}")

summary_results.append(
    {
        "№": "H2",
        "Гипотеза": "Маржинальность: Урал vs Алтай",
        "Критерий": "t-критерий Уэлча",
        "p-value": f"{p_h2:.2e}",
        "Эффект": f"{m_ural.mean():.2f}% vs {m_altai.mean():.2f}% ({diff_h2:+.2f} п.п.)",
        "Итог": "Отвергаем H0" if p_h2 < ALPHA else "Не отвергаем H0",
    }
)

# Визуализация H2
plt.figure(figsize=(8.5, 5))
ax = sns.boxplot(
    data=df,
    x="region",
    y="margin_pct",
    order=["Южный Урал", "Алтай"],
    palette=[REGION_COLORS["Южный Урал"], REGION_COLORS["Алтай"]],
    width=0.45,
)
means_h2 = [m_ural.mean(), m_altai.mean()]
ax.scatter([0, 1], means_h2, color="white", edgecolor="black", s=70, zorder=5, label="Среднее")
for i, val in enumerate(means_h2):
    ax.text(
        i,
        val + 1.5,
        f"Ср.: {val:.2f}%",
        ha="center",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85),
    )

plt.title(
    f"Гипотеза №2: Маржинальность туристических поездок по регионам\n"
    f"(t Уэлча = {t_h2:.2f}, p-value = {p_h2:.2e})"
)
plt.xlabel("Регион")
plt.ylabel("Валовая маржинальность, %")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "h2_margin_region.png"), dpi=150)
plt.show()
plt.close()

# Выводы H2
print("\n[Статистический вывод]")
print(
    f"По двустороннему t-критерию Уэлча выявлено статистически значимое различие средней "
    f"маржинальности между регионами (t = {t_h2:.2f}, p-value = {p_h2:.2e} < {ALPHA}). "
    f"Отвергаем H0: на Южном Урале средняя маржинальность выше ({m_ural.mean():.2f}% против {m_altai.mean():.2f}%)."
)
print("[Бизнес-вывод]")
print(
    "Туры на Южном Урале имеют более высокую и стабильную процентную маржинальность. "
    "Для Алтая стоит провести аудит себестоимости и условий подрядчиков, чтобы сократить разброс "
    "и повысить маржу. При этом важно дополнительно оценивать абсолютную прибыль в рублях, "
    "так как средний чек алтайских туров заметно выше."
)


# ==============================================================================
# ГИПОТЕЗА №3. Горизонт планирования: Алтай vs Южный Урал (Манна — Уитни)
# ==============================================================================
print("\n" + "=" * 90)
print("ГИПОТЕЗА №3. Горизонт планирования поездок: Алтай vs Южный Урал")
print("-" * 90)
print("Бизнес-вопрос: Бронируют ли туры на Алтай раньше, чем на Южный Урал?")
print("H0: Распределения глубины бронирования (lead_days) на Алтае и Южном Урале совпадают.")
print("H1: Туры на Алтай бронируют статистически значимо раньше, чем на Южный Урал (односторонняя).")
print("Критерий: U-критерий Манна — Уитни (скошенное распределение, две независимые выборки).")
print("-" * 90)

ural_lead = df.loc[df["region"] == "Южный Урал", "lead_days"]
altai_lead = df.loc[df["region"] == "Алтай", "lead_days"]

print("Описательная статистика глубины бронирования (дней до поездки):")
print(df.groupby("region")["lead_days"].agg(["count", "mean", "median", "std", "min", "max"]).round(1))

u_h3, p_h3 = stats.mannwhitneyu(altai_lead, ural_lead, alternative="greater")

altai_med = altai_lead.median()
ural_med = ural_lead.median()
altai_iqr = altai_lead.quantile(0.75) - altai_lead.quantile(0.25)
ural_iqr = ural_lead.quantile(0.75) - ural_lead.quantile(0.25)

print(
    f"\nМедиана (IQR): Алтай = {altai_med:.0f} дн. ({altai_iqr:.0f}) | "
    f"Южный Урал = {ural_med:.0f} дн. ({ural_iqr:.0f})"
)
print(f"U = {u_h3:,.1f}, p-value (односторонний) = {p_h3:.2e}")

summary_results.append(
    {
        "№": "H3",
        "Гипотеза": "Горизонт брони: Алтай > Урал",
        "Критерий": "Манна — Уитни",
        "p-value": f"{p_h3:.2e}",
        "Эффект": f"Мед.: {altai_med:.0f} vs {ural_med:.0f} дн.",
        "Итог": "Отвергаем H0" if p_h3 < ALPHA else "Не отвергаем H0",
    }
)

# Визуализация H3
plt.figure(figsize=(8.5, 5))
ax = sns.boxplot(
    data=df,
    x="region",
    y="lead_days",
    order=["Южный Урал", "Алтай"],
    palette=[REGION_COLORS["Южный Урал"], REGION_COLORS["Алтай"]],
    width=0.45,
)
for i, (med, iqr) in enumerate([(ural_med, ural_iqr), (altai_med, altai_iqr)]):
    ax.text(
        i,
        med + 6,
        f"Мед.: {med:.0f} дн.\n(IQR: {iqr:.0f})",
        ha="center",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.85),
    )

plt.title(
    f"Гипотеза №3: Горизонт планирования поездок по регионам\n"
    f"(U Манна — Уитни = {u_h3:,.0f}, p-value = {p_h3:.2e})"
)
plt.xlabel("Регион")
plt.ylabel("За сколько дней забронирован тур")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "h3_lead_days_region.png"), dpi=150)
plt.show()
plt.close()

# Выводы H3
print("\n[Статистический вывод]")
print(
    f"Односторонний критерий Манна — Уитни подтвердил статистически значимое различие "
    f"(U = {u_h3:,.0f}, p-value = {p_h3:.2e} < {ALPHA}). Отвергаем H0: туры на Алтай "
    f"бронируют существенно раньше (медиана {altai_med:.0f} дней против {ural_med:.0f} дней на Южном Урале)."
)
print("[Бизнес-вывод]")
print(
    "Алтай требует заранее запланированного отпуска и покупки авиабилетов, поэтому рекламу "
    "и акции раннего бронирования по нему нужно запускать за 2–3 месяца до старта. "
    "Южный Урал — более доступное направление короткого отдыха, где эффективнее постоянная реклама "
    "и спецпредложения на ближайшие 1–3 недели."
)


# ==============================================================================
# ГИПОТЕЗА №4. Дополнительные траты по 3 сегментам (Краскел — Уоллис + Холм)
# ==============================================================================
print("\n" + "=" * 90)
print("ГИПОТЕЗА №4. Дополнительные траты в туре по трём сегментам")
print("-" * 90)
print("Бизнес-вопрос: Различается ли размер дополнительных трат в зависимости от сегмента туриста?")
print("H0: Распределения дополнительных трат во всех трёх сегментах одинаковы.")
print("H1: Хотя бы в одном сегменте распределение дополнительных трат отличается.")
print("Критерий: Краскела — Уоллиса + попарные тесты Манна — Уитни с поправкой Холма.")
print("-" * 90)

segment_order = ["Продвинутый турист", "Новичок", "Семья с детьми"]

# Описательные статистики
summary_h4 = (
    df.groupby("segment")["extra_spending"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .reindex(segment_order)
)
summary_h4["Q1"] = df.groupby("segment")["extra_spending"].quantile(0.25)
summary_h4["Q3"] = df.groupby("segment")["extra_spending"].quantile(0.75)
summary_h4["IQR"] = summary_h4["Q3"] - summary_h4["Q1"]

print("Описательные статистики дополнительных трат (руб.) по сегментам:")
print(summary_h4.round(1))

# Общий тест Краскела — Уоллиса
groups_h4 = [df.loc[df["segment"] == seg, "extra_spending"] for seg in segment_order]
h_stat_h4, p_h4 = stats.kruskal(*groups_h4)
eps2_h4 = (h_stat_h4 - 3 + 1) / (len(df) - 3)  # Размер эффекта эпсилон-квадрат

print(f"\nКритерий Краскела — Уоллиса: H = {h_stat_h4:.2f}, df = 2, p-value = {p_h4:.2e}, ε² = {eps2_h4:.3f}")

# Попарные сравнения с поправкой Холма
pairwise_results = []
for seg1, seg2 in combinations(segment_order, 2):
    g1 = df.loc[df["segment"] == seg1, "extra_spending"]
    g2 = df.loc[df["segment"] == seg2, "extra_spending"]
    u_pair, p_pair = stats.mannwhitneyu(g1, g2, alternative="two-sided", method="asymptotic")
    pairwise_results.append(
        {"Сегмент 1": seg1, "Сегмент 2": seg2, "U-статистика": u_pair, "p-value": p_pair}
    )

pairwise_df = pd.DataFrame(pairwise_results)
pairwise_df["p-value (Холм)"] = multipletests(pairwise_df["p-value"], method="holm")[1]

print("\nПопарные сравнения (Манна — Уитни + поправка Холма):")
print(pairwise_df.to_string(index=False))

med_fam = summary_h4.loc["Семья с детьми", "median"]
med_nov = summary_h4.loc["Новичок", "median"]
med_pro = summary_h4.loc["Продвинутый турист", "median"]

summary_results.append(
    {
        "№": "H4",
        "Гипотеза": "Доп. траты по 3 сегментам",
        "Критерий": "Краскел — Уоллис + Холм",
        "p-value": f"{p_h4:.2e}",
        "Эффект": f"Семья {med_fam:.0f} > Нов {med_nov:.0f} > Профи {med_pro:.0f} ₽",
        "Итог": "Отвергаем H0" if p_h4 < ALPHA else "Не отвергаем H0",
    }
)

# Визуализация H4
plt.figure(figsize=(9.5, 5.5))
ax = sns.boxplot(
    data=df,
    x="segment",
    y="extra_spending",
    order=segment_order,
    palette=[SEGMENT_COLORS[seg] for seg in segment_order],
    width=0.5,
    showfliers=False,
)
for i, seg in enumerate(segment_order):
    med_val = summary_h4.loc[seg, "median"]
    q3_val = summary_h4.loc[seg, "Q3"]
    ax.text(
        i,
        q3_val + 800,
        f"Мед.: {med_val:,.0f} ₽".replace(",", " "),
        ha="center",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.85),
    )

plt.title(
    f"Гипотеза №4: Дополнительные траты туристов по сегментам\n"
    f"(Краскел — Уоллис H = {h_stat_h4:.2f}, p-value = {p_h4:.2e}, ε² = {eps2_h4:.3f})"
)
plt.xlabel("Сегмент туриста")
plt.ylabel("Дополнительные траты, руб.")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "h4_extra_spending_segment.png"), dpi=150)
plt.show()
plt.close()

# Выводы H4
print("\n[Статистический вывод]")
print(
    f"Критерий Краскела — Уоллиса выявил статистически значимые различия дополнительных трат "
    f"между сегментами (H = {h_stat_h4:.2f}, df = 2, p-value = {p_h4:.2e} < {ALPHA}; ε² = {eps2_h4:.3f}). "
    f"Отвергаем H0. Попарные сравнения с поправкой Холма подтвердили значимые различия между всеми тремя парами."
)
print("[Бизнес-вывод]")
print(
    f"Наибольшие доптраты приносят «Семьи с детьми» (медиана {med_fam:.0f} руб.), далее идут "
    f"«Новички» ({med_nov:.0f} руб.), и меньше всего тратят «Продвинутые туристы» ({med_pro:.0f} руб.), "
    f"у которых обычно есть своё снаряжение. Стоит развивать пакетные допуслуги под каждый сегмент: "
    f"семейные активности и баню — для семей, прокат снаряжения — для новичков."
)


# ==============================================================================
# ГИПОТЕЗА №5. Антистресс-эффект поездки (Парный критерий Уилкоксона)
# ==============================================================================
print("\n" + "=" * 90)
print("ГИПОТЕЗА №5. Антистресс-эффект поездки (до и после тура)")
print("-" * 90)
print("Бизнес-вопрос: Снижается ли уровень стресса туристов после активного отдыха?")
print("H0: Медианная разность уровня стресса до и после поездки равна нулю.")
print("H1: После поездки уровень стресса статистически значимо ниже, чем до неё (односторонняя).")
print("Критерий: парный критерий Уилкоксона (зависимые выборки, порядковая шкала 1–10).")
print("-" * 90)

w_h5, p_h5 = stats.wilcoxon(df["stress_before"], df["stress_after"], alternative="greater")
pct_improved = (df["stress_before"] > df["stress_after"]).mean() * 100
med_before = df["stress_before"].median()
med_after = df["stress_after"].median()
drop_small = df.loc[df["group_size"] <= 10, "stress_reduction"].mean()
drop_large = df.loc[df["group_size"] > 10, "stress_reduction"].mean()

print(f"Медиана стресса: ДО = {med_before:.1f} -> ПОСЛЕ = {med_after:.1f}")
print(f"Стресс снизился у {pct_improved:.1f}% туристов | W = {w_h5:,.1f}, p-value = {p_h5:.2e}")
print(
    f"Доп. наблюдение: в группах ≤ 10 чел. стресс падает в среднем на {drop_small:.2f} балла, "
    f"в группах > 10 чел. — на {drop_large:.2f} балла."
)

summary_results.append(
    {
        "№": "H5",
        "Гипотеза": "Снижение стресса после тура",
        "Критерий": "Парный Уилкоксон",
        "p-value": f"{p_h5:.2e}",
        "Эффект": f"Мед.: {med_before:.0f} -> {med_after:.0f} ({pct_improved:.1f}% лучше)",
        "Итог": "Отвергаем H0" if p_h5 < ALPHA else "Не отвергаем H0",
    }
)

# Визуализация H5
stress_long = df.melt(
    value_vars=["stress_before", "stress_after"],
    var_name="period",
    value_name="stress",
)
stress_long["period"] = stress_long["period"].map(
    {"stress_before": "До поездки", "stress_after": "После поездки"}
)

plt.figure(figsize=(9, 5))
sns.countplot(
    data=stress_long,
    x="stress",
    hue="period",
    hue_order=["До поездки", "После поездки"],
    palette={"До поездки": "#E76F51", "После поездки": "#2A9D8F"},
)
plt.title(
    f"Гипотеза №5: Уровень стресса туристов до и после поездки\n"
    f"(Уилкоксон W = {w_h5:,.0f}, p-value = {p_h5:.2e}; улучшение у {pct_improved:.1f}% клиентов)"
)
plt.xlabel("Уровень стресса (баллы, от 1 до 10)")
plt.ylabel("Количество туристов")
plt.legend(title="Период")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "h5_stress_before_after.png"), dpi=150)
plt.show()
plt.close()

# Выводы H5
print("\n[Статистический вывод]")
print(
    f"Парный критерий Уилкоксона подтвердил статистически значимое снижение уровня стресса "
    f"после тура (W = {w_h5:,.0f}, p-value = {p_h5:.2e} < {ALPHA}). Отвергаем H0: медианный стресс "
    f"упал с {med_before:.0f} до {med_after:.0f} баллов, улучшение отмечено у {pct_improved:.1f}% участников."
)
print("[Бизнес-вывод]")
print(
    "Выраженный антистресс-эффект можно использовать как сильный аргумент в маркетинге туров "
    "(формат перезагрузки и цифрового детокса). При этом в больших группах (> 10 чел.) эффект "
    "слабее, что важно учитывать при стандартизации размера групп."
)


# ==============================================================================
# ГИПОТЕЗА №6. Размер группы и оценка эффекта после поездки (Спирмен)
# ==============================================================================
print("\n" + "=" * 90)
print("ГИПОТЕЗА №6. Влияние размера группы на оценку эффекта после поездки")
print("-" * 90)
print("Бизнес-вопрос: Связана ли численность туристической группы с оценкой эффекта после поездки?")
print("H0: Монотонной связи между размером группы и оценкой эффекта после поездки нет.")
print("H1: Между размером группы и оценкой эффекта после поездки есть значимая монотонная связь.")
print("Критерий: ранговая корреляция Спирмена (количественная и порядковая переменные).")
print("-" * 90)

print(df[["group_size", "post_trip_effect"]].describe().round(2))

rho_h6, p_h6 = stats.spearmanr(df["group_size"], df["post_trip_effect"], alternative="two-sided")
eff_small = df.loc[df["group_size"] <= 10, "post_trip_effect"].mean()
eff_large = df.loc[df["group_size"] > 10, "post_trip_effect"].mean()

print(f"\nКорреляция Спирмена: ρ = {rho_h6:.3f}, p-value = {p_h6:.2e}")
print(f"Средняя оценка эффекта: группы ≤ 10 чел. = {eff_small:.2f} | группы > 10 чел. = {eff_large:.2f}")

summary_results.append(
    {
        "№": "H6",
        "Гипотеза": "Размер группы и оценка эффекта",
        "Критерий": "Корреляция Спирмена",
        "p-value": f"{p_h6:.2e}",
        "Эффект": f"ρ = {rho_h6:.3f} (≤10: {eff_small:.2f} vs >10: {eff_large:.2f})",
        "Итог": "Отвергаем H0" if p_h6 < ALPHA else "Не отвергаем H0",
    }
)

# Визуализация H6
order_gs = sorted(df["group_size"].unique())
mean_by_gs = df.groupby("group_size")["post_trip_effect"].mean().reindex(order_gs)

plt.figure(figsize=(11, 5.5))
sns.boxplot(
    data=df,
    x="group_size",
    y="post_trip_effect",
    order=order_gs,
    color="#A8DADC",
    showfliers=False,
)
sns.stripplot(
    data=df,
    x="group_size",
    y="post_trip_effect",
    order=order_gs,
    color="#1D3557",
    jitter=0.2,
    alpha=0.2,
    size=2.5,
)
plt.plot(range(len(order_gs)), mean_by_gs.values, color="#E76F51", marker="o", linewidth=2, label="Средняя оценка")
plt.axvline(order_gs.index(10) + 0.5, color="#C1121F", linestyle="--", linewidth=1.6, label="Порог 10 человек")

plt.title(
    f"Гипотеза №6: Оценка эффекта после поездки в зависимости от размера группы\n"
    f"(Корреляция Спирмена ρ = {rho_h6:.3f}, p-value = {p_h6:.2e})"
)
plt.xlabel("Размер туристической группы, чел.")
plt.ylabel("Оценка эффекта после поездки, баллы (1–10)")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "h6_group_size_effect.png"), dpi=150)
plt.show()
plt.close()

# Выводы H6
print("\n[Статистический вывод]")
print(
    f"Корреляция Спирмена выявила статистически значимую заметную отрицательную связь между "
    f"размером группы и оценкой эффекта (ρ = {rho_h6:.3f}, p-value = {p_h6:.2e} < {ALPHA}). "
    f"Отвергаем H0: в группах свыше 10 человек средняя оценка снижается с {eff_small:.2f} до {eff_large:.2f} балла."
)
print("[Бизнес-вывод]")
print(
    "Увеличение группы свыше 10 участников заметно снижает субъективное качество отдыха. "
    "Рекомендуется ограничить размер группы до 10 человек на одного гида или делить большие "
    "заезды на подгруппы. При этом корреляция не доказывает строгую причинность — эффект "
    "желательно подтвердить в пилотном тесте."
)


# ==============================================================================
# ГИПОТЕЗА №7. Сравнение возвращаемости клиентов между регионами (Z-критерий)
# ==============================================================================
print("\n" + "=" * 90)
print("ГИПОТЕЗА №7. Сравнение возвращаемости клиентов между регионами")
print("-" * 90)
print("Бизнес-вопрос: Отличается ли доля повторных бронирований на Южном Урале и Алтае?")
print("H0: Доли повторных бронирований на Южном Урале и Алтае равны.")
print("H1: Доли повторных бронирований между регионами значимо различаются (двусторонняя).")
print("Критерий: Z-критерий для двух независимых долей (бинарный исход, большие выборки).")
print("-" * 90)

r_ural = df.loc[df["region"] == "Южный Урал", "repeat_flag"]
r_altai = df.loc[df["region"] == "Алтай", "repeat_flag"]

n1, n2 = len(r_ural), len(r_altai)
k1, k2 = int(r_ural.sum()), int(r_altai.sum())
p1, p2 = k1 / n1, k2 / n2

p_pool = (k1 + k2) / (n1 + n2)
z_h7 = (p1 - p2) / np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
p_h7 = 2 * (1 - stats.norm.cdf(abs(z_h7)))
diff_h7 = (p1 - p2) * 100

print(f"RBR Южный Урал = {p1 * 100:.1f}% ({k1}/{n1}) | RBR Алтай = {p2 * 100:.1f}% ({k2}/{n2})")
print(f"Разница: {diff_h7:+.1f} п.п. | Z = {z_h7:.2f}, p-value = {p_h7:.2e}")

summary_results.append(
    {
        "№": "H7",
        "Гипотеза": "Возвращаемость: Урал vs Алтай",
        "Критерий": "Z-критерий долей",
        "p-value": f"{p_h7:.2e}",
        "Эффект": f"{p1 * 100:.1f}% vs {p2 * 100:.1f}% ({diff_h7:+.1f} п.п.)",
        "Итог": "Отвергаем H0" if p_h7 < ALPHA else "Не отвергаем H0",
    }
)

# Сохраняем сводную таблицу сразу после расчёта всех 7 гипотез (ДО показа последнего графика)
summary_df = pd.DataFrame(summary_results)
summary_df.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")

# Визуализация H7
plt.figure(figsize=(8, 5))
ax = sns.barplot(
    data=df,
    x="region",
    y="repeat_pct",
    order=["Южный Урал", "Алтай"],
    palette=[REGION_COLORS["Южный Урал"], REGION_COLORS["Алтай"]],
    errorbar=("ci", 95),
    width=0.5,
)
for i, (pct, k_val, n_val) in enumerate([(p1 * 100, k1, n1), (p2 * 100, k2, n2)]):
    ax.text(i, pct + 4, f"{pct:.1f}%\n({k_val}/{n_val})", ha="center", fontweight="bold", fontsize=10.5)

plt.title(
    f"Гипотеза №7: Доля повторных бронирований по регионам\n"
    f"(Z = {z_h7:.2f}, p-value = {p_h7:.2e}, разница {diff_h7:+.1f} п.п.)"
)
plt.xlabel("Регион")
plt.ylabel("Доля повторных бронирований, % (95% ДИ)")
plt.ylim(0, 68)
plt.tight_layout()
plt.savefig(os.path.join(CHARTS_DIR, "h7_repeat_region.png"), dpi=150)
plt.show()
plt.close()

# Выводы H7
print("\n[Статистический вывод]")
print(
    f"Двусторонний Z-критерий для двух долей выявил статистически значимую разницу "
    f"в возвращаемости между регионами (Z = {z_h7:.2f}, p-value = {p_h7:.2e} < {ALPHA}). "
    f"Отвергаем H0: на Южный Урал возвращаются чаще ({p1 * 100:.1f}% против {p2 * 100:.1f}% на Алтае)."
)
print("[Бизнес-вывод]")
print(
    "Южный Урал проще и дешевле для повторных поездок, поэтому он лучше формирует базу "
    "постоянных клиентов. Рекомендуется выстроить воронку кросс-продаж: привлекать новичков "
    "через короткие туры на Южный Урал, а постоянным клиентам предлагать флагманские туры на Алтай "
    "(и наоборот — участникам алтайских маршрутов предлагать уикенд-туры на Урал со скидкой)."
)


# ==============================================================================
# ОБЩИЕ ИТОГИ ПРОЕКТА И РЕКОМЕНДАЦИИ
# ==============================================================================
print("\n" + "=" * 90)
print("ОБЩИЕ ИТОГИ ПРОЕКТА «ТРОПА & ГОРИЗОНТ»")
print("=" * 90)

print("\nСводная таблица проверки всех 7 гипотез (α = 0.05):\n")
print(summary_df.to_string(index=False))

print(
    f"""
ОСНОВНЫЕ ВЫВОДЫ И РЕКОМЕНДАЦИИ ДЛЯ БИЗНЕСА:
------------------------------------------------------------------------------------------
1. Трансфер — главный рычаг лояльности (H1):
   Клиенты с трансфером возвращаются почти вдвое чаще ({rbr_yes:.1f}% против {rbr_no:.1f}%).
   -> Включить трансфер в базовые пакеты для новичков и семей с детьми.

2. Контроль размера групп повышает качество продукта (H5, H6):
   Туры надёжно снижают стресс ({pct_improved:.1f}% туристов), но при размере группы больше
   10 человек падают и итоговая оценка эффекта (ρ = {rho_h6:.3f}), и снятие стресса.
   -> Закрепить стандарт не более 10 человек на одного гида.

3. Разные маркетинговые стратегии для регионов (H3, H7):
   Алтай бронируют сильно заранее (медиана {altai_med:.0f} дн.), а на Южный Урал едут спонтаннее
   (медиана {ural_med:.0f} дн.) и возвращаются чаще ({p1 * 100:.1f}% против {p2 * 100:.1f}%).
   -> Алтай продвигать акциями раннего бронирования за 2–3 месяца; Урал использовать для
      быстрых продаж и выстраивания повторных поездок с последующим переходом на Алтай.

4. Рост прибыли за счёт маржинальности и допуслуг (H2, H4):
   Южный Урал стабильнее и выше по процентной марже ({m_ural.mean():.2f}% vs {m_altai.mean():.2f}%),
   а «Семьи с детьми» лидируют по доптратам в поездке (медиана {med_fam:.0f} руб.).
   -> Оптимизировать себестоимость туров на Алтае и развивать адресные пакеты допуслуг
      под каждый сегмент.

ОГРАНИЧЕНИЯ ИССЛЕДОВАНИЯ:
------------------------------------------------------------------------------------------
• Все выводы основаны на наблюдательных данных: статистические связи не доказывают строгую
  причинно-следственную зависимость (на результаты могут влиять сезонность, маршрут и др.).
• Перед масштабированием ключевых изменений (включение трансфера, лимит группы в 10 чел.)
  стоит провести пилотные A/B-тесты.

ПРОВЕРКА СОХРАНЁННЫХ ФАЙЛОВ:
------------------------------------------------------------------------------------------
• Папка проекта: {BASE_DIR}
• Датасет: {DATASET_PATH} (создан: {os.path.exists(DATASET_PATH)})
• Графики: {CHARTS_DIR} (файлов: {len(os.listdir(CHARTS_DIR))})
• Сводная таблица: {SUMMARY_PATH} (создан: {os.path.exists(SUMMARY_PATH)})
"""
)