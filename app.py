"""Streamlit interface for corpus-level comparison of numeric indicators."""

import io

import pandas as pd
import streamlit as st

from processor import bootstrap_difference


st.set_page_config(page_title="Bootstrap CI для двух корпусов", page_icon="📚", layout="wide")
st.title("Доверительный интервал для разности средних")
st.write(
    "Сравните числовой показатель в двух независимых группах: например, длину "
    "документа в словах, оценку тональности или долю размеченных единиц. "
    "Расчёт использует непараметрический бутстрэп и не подгоняет нормальное "
    "распределение к исходным наблюдениям."
)

with st.sidebar:
    st.header("Параметры")
    method_label = st.selectbox("Способ построения интервала", [
        "BCa (смещение и асимметрия)", "Процентильный", "Обращённый процентильный", "Студентизированный (bootstrap-t)"
    ])
    method = {
        "BCa (смещение и асимметрия)": "bca",
        "Процентильный": "percentile",
        "Обращённый процентильный": "basic",
        "Студентизированный (bootstrap-t)": "studentized",
    }[method_label]
    confidence = st.select_slider("Доверительный уровень", options=[0.90, 0.95, 0.99], value=0.95)
    n_resamples = st.number_input("Число бутстрэп-повторов", 200, 100000, 9999, step=1000)
    seed = st.number_input("Seed (для воспроизводимости)", 0, 2**31 - 1, 2026)

uploaded = st.file_uploader("Загрузите CSV с колонками-группой и числовым показателем", type=["csv"])
if uploaded is None:
    sample = pd.DataFrame({
        "корпус": ["A"] * 8 + ["B"] * 8,
        "длина_слов": [112, 95, 148, 101, 174, 123, 108, 139, 90, 86, 117, 99, 132, 105, 78, 111],
    })
    st.caption("Показан маленький демонстрационный пример; замените его своими данными.")
else:
    try:
        sample = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Не удалось прочитать CSV: {exc}")
        st.stop()

if sample.empty:
    st.error("В CSV нет строк.")
    st.stop()

st.subheader("Данные")
st.dataframe(sample.head(20), use_container_width=True)
c1, c2 = st.columns(2)
with c1:
    group_col = st.selectbox("Столбец с группой", sample.columns, index=0)
with c2:
    numeric_options = [c for c in sample.columns if pd.api.types.is_numeric_dtype(sample[c])]
    if not numeric_options:
        st.error("CSV должен содержать хотя бы один числовой столбец.")
        st.stop()
    value_col = st.selectbox("Числовой показатель", numeric_options)

groups = list(pd.unique(sample[group_col].dropna()))
if len(groups) != 2:
    st.error(f"В выбранном столбце должно быть ровно две группы; найдено: {len(groups)}.")
    st.stop()
g1 = st.selectbox("Первая группа", groups, index=0)
g2 = st.selectbox("Вторая группа", groups, index=1)
if g1 == g2:
    st.error("Выберите две разные группы.")
    st.stop()

def take(group):
    values = pd.to_numeric(sample.loc[sample[group_col] == group, value_col], errors="coerce").dropna()
    return values.to_numpy(dtype=float)

x, y = take(g1), take(g2)
st.caption(f"После удаления пропусков: n({g1}) = {len(x)}, n({g2}) = {len(y)}. Разность задана как среднее первой группы минус второй.")
if st.button("Рассчитать доверительный интервал", type="primary"):
    try:
        result = bootstrap_difference(x, y, confidence_level=confidence,
                                      n_resamples=int(n_resamples), method=method, seed=int(seed))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    a, b, c = st.columns(3)
    a.metric("Разность средних", f"{result.estimate:.4g}")
    b.metric(f"Нижняя граница {confidence:.0%}", f"{result.lower:.4g}")
    c.metric(f"Верхняя граница {confidence:.0%}", f"{result.upper:.4g}")
    st.write(f"Бутстрэп-оценка стандартной ошибки: **{result.standard_error:.4g}**. Метод: **{method_label}**; повторов: **{int(n_resamples):,}**.")
    if result.lower <= 0 <= result.upper:
        st.info("Интервал содержит ноль: при выбранном уровне данных недостаточно, чтобы исключить отсутствие разности.")
    else:
        st.info("Интервал не содержит ноль; статистическая определённость эффекта не заменяет оценку его предметной важности.")
    st.subheader("Бутстрэп-распределение разности средних")
    hist = pd.DataFrame({"Разность": result.replicates})
    st.bar_chart(hist["Разность"].value_counts(bins=45, sort=False).sort_index())
    report = pd.DataFrame([{
        "group_1": str(g1), "group_2": str(g2), "n_1": len(x), "n_2": len(y),
        "estimate_mean_difference": result.estimate, "ci_lower": result.lower,
        "ci_upper": result.upper, "confidence_level": confidence,
        "method": method, "bootstrap_repetitions": int(n_resamples), "seed": int(seed),
    }])
    st.download_button("Скачать результат CSV", report.to_csv(index=False).encode("utf-8-sig"),
                       "bootstrap_ci_result.csv", "text/csv")

with st.expander("Как подготовить файл"):
    st.code("корпус,длина_слов\nA,112\nA,95\nB,90\nB,86", language="csv")
    st.write("Одна строка — один независимый документ/участник. Для повторных измерений, парных документов, кластерной или временной структуры обычное независимое ресэмплирование не подходит.")
