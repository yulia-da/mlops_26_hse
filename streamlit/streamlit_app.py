"""Анализ предсказаний модели Airbnb: streamlit run streamlit_app.py."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import r2_score

st.set_page_config(page_title="Airbnb — анализ предсказаний", layout="wide")
st.title("Анализ предсказаний Airbnb")
st.caption("Цена за ночь в GBP. Для сравнения загрузите два CSV с колонкой predicted_price.")

examples = Path(__file__).parent / "examples"
col1, col2 = st.columns(2)
with col1:
    base_file = st.file_uploader("Базовая выборка (CSV)", type=["csv"], key="base")
with col2:
    new_file = st.file_uploader("Новая выборка (CSV)", type=["csv"], key="new")


def load_csv(file):
    df = pd.read_csv(file, dtype={"listing_id": "string"})
    if "predicted_price" not in df or df.empty:
        raise ValueError("CSV должен содержать колонку predicted_price и хотя бы одну строку.")
    df["predicted_price"] = pd.to_numeric(df["predicted_price"], errors="coerce")
    if not np.isfinite(df["predicted_price"]).all() or (df["predicted_price"] <= 0).any():
        raise ValueError("Предсказания должны быть положительными числами.")
    return df


try:
    base = load_csv(base_file if base_file is not None else examples / "reference_predictions.csv")
    new = load_csv(new_file if new_file is not None else examples / "current_predictions.csv")
except (ValueError, OSError) as error:
    st.error(f"Ошибка загрузки CSV: {error}")
    st.stop()


base_price, new_price = base["predicted_price"], new["predicted_price"]

st.subheader("Новая выборка")
c1, c2, c3 = st.columns(3)
c1.metric("Количество объектов", len(new))
c2.metric("Средний прогноз", f"£{new_price.mean():.2f}")
c3.metric("Медианный прогноз", f"£{new_price.median():.2f}")

st.subheader("Распределение прогнозов")
# Общие интервалы и доли объектов позволяют сравнивать выборки разного размера.
bins = np.histogram_bin_edges(pd.concat([base_price, new_price]), bins=30)
decimals = max(0, int(np.ceil(-np.log10(bins[1] - bins[0]))))
labels = [f"{a:.{decimals}f}–{b:.{decimals}f}" for a, b in zip(bins[:-1], bins[1:])]
hist = pd.DataFrame({
    "Базовая": np.histogram(base_price, bins=bins)[0] / len(base_price),
    "Новая": np.histogram(new_price, bins=bins)[0] / len(new_price),
}, index=pd.Index(labels, name="Цена, £"))
hist = hist.reset_index().melt(id_vars="Цена, £", var_name="Выборка", value_name="Доля")
chart = alt.Chart(hist).mark_bar().encode(
    x=alt.X("Цена, £:O", sort=labels, axis=alt.Axis(labelAngle=-45)),
    xOffset="Выборка:N",
    y=alt.Y("Доля:Q", axis=alt.Axis(format=".0%"), title="Доля объектов"),
    color="Выборка:N",
    tooltip=["Цена, £:N", "Выборка:N", alt.Tooltip("Доля:Q", format=".1%")],
)
st.altair_chart(chart, use_container_width=True)

st.subheader("Сравнение медианы и разброса")
alt.data_transformers.disable_max_rows()
prices = pd.concat([
    pd.DataFrame({"Выборка": "Базовая", "Цена": base_price}),
    pd.DataFrame({"Выборка": "Новая", "Цена": new_price}),
], ignore_index=True)
st.altair_chart(
    alt.Chart(prices).mark_boxplot().encode(x="Цена:Q", y="Выборка:N", color="Выборка:N"),
    use_container_width=True,
)

st.subheader("Описательная статистика")
stats = pd.DataFrame({"Базовая": base_price.describe(), "Новая": new_price.describe()})
st.dataframe(stats.round(2))

def quality_metrics(df):
    if "actual_price" not in df:
        return {"MAE, £": np.nan, "RMSE, £": np.nan, "R²": np.nan, "Объектов с фактической ценой": 0}
    actual = pd.to_numeric(df["actual_price"], errors="coerce")
    valid = np.isfinite(actual) & (actual > 0)
    error = df.loc[valid, "predicted_price"] - actual[valid]
    r2 = r2_score(actual[valid], df.loc[valid, "predicted_price"]) if valid.sum() >= 2 and actual[valid].nunique() > 1 else np.nan
    return {
        "MAE, £": error.abs().mean(),
        "RMSE, £": np.sqrt((error ** 2).mean()),
        "R²": r2,
        "Объектов с фактической ценой": int(valid.sum()),
    }

st.subheader("Качество предсказаний")
quality = pd.DataFrame({
    "Базовая": quality_metrics(base),
    "Новая": quality_metrics(new),
})
if quality.loc["Объектов с фактической ценой"].sum() > 0:
    quality.loc[["MAE, £", "RMSE, £"]] = quality.loc[["MAE, £", "RMSE, £"]].round(2)
    quality.loc["R²"] = quality.loc["R²"].round(3)
    st.dataframe(quality)
    st.caption("Метрики рассчитаны только на объектах с известной фактической ценой. Чем меньше MAE и RMSE и выше R², тем лучше.")
else:
    st.info("Для расчёта MAE, RMSE и R² нужен столбец actual_price.")

st.subheader("Фактические и предсказанные цены")

for title, df in [("Базовая выборка", base), ("Новая выборка", new)]:
    st.markdown(f"**{title}**")
    columns = [c for c in ["listing_id", "actual_price", "predicted_price"] if c in df]
    table = df[columns].copy()
    if "actual_price" not in table:
        st.caption("Фактические цены отсутствуют в CSV.")
    for col in ["actual_price", "predicted_price"]:
        if col in table:
            table[col] = pd.to_numeric(table[col], errors="coerce").round(2)
    table = table.rename(columns={
        "listing_id": "ID объявления",
        "actual_price": "Фактическая цена, £",
        "predicted_price": "Предсказанная цена, £",
    })
    st.dataframe(table, hide_index=True, column_config={
        "Фактическая цена, £": st.column_config.NumberColumn(format="%.2f"),
        "Предсказанная цена, £": st.column_config.NumberColumn(format="%.2f"),
    })

