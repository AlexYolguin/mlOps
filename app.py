"""Compare two sets of price predictions with Streamlit."""

from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from mlops_project.predictions import prediction_summary, read_predictions


def main():
    st.set_page_config(page_title="Прогнозы Airbnb London", layout="wide")
    st.title("Сравнение прогнозов цены жилья")
    st.caption("Airbnb London · GBP · базовая и новая выборки")
    st.write("Загрузите два CSV со столбцом `price_gbp`: числовым прогнозом цены в GBP.")

    reference_column, current_column = st.columns(2)
    with reference_column:
        reference_file = st.file_uploader("Базовая выборка", type="csv", key="reference")
    with current_column:
        current_file = st.file_uploader("Новая выборка", type="csv", key="current")

    samples = {}
    for label, uploaded, column in (
        ("Базовая", reference_file, reference_column),
        ("Новая", current_file, current_column),
    ):
        if uploaded is not None:
            try:
                samples[label] = read_predictions(BytesIO(uploaded.getvalue()))
            except ValueError as error:
                column.error(str(error))
            else:
                column.caption(uploaded.name)
                column.metric("Объектов", len(samples[label]))

    if len(samples) != 2:
        st.info("Для сравнения загрузите два корректных CSV.")
        st.stop()

    summaries = pd.DataFrame({
        label: prediction_summary(values) for label, values in samples.items()
    })
    st.subheader("Статистики прогнозов")
    st.dataframe(
        summaries.drop(index="count").rename(index={
            "mean": "Среднее, GBP",
            "median": "Медиана, GBP",
            "p05": "5-й процентиль, GBP",
            "p95": "95-й процентиль, GBP",
            "min": "Минимум, GBP",
            "max": "Максимум, GBP",
            "negative_count": "Отрицательных прогнозов",
        }).round(2),
        width="stretch",
    )

    histogram_column, ecdf_column = st.columns(2)
    bins = np.histogram_bin_edges(np.concatenate(list(samples.values())), bins=30)
    histogram = Figure(figsize=(7, 4), layout="constrained")
    histogram_axis = histogram.subplots()
    ecdf = Figure(figsize=(7, 4), layout="constrained")
    ecdf_axis = ecdf.subplots()
    for label, values in samples.items():
        histogram_axis.hist(
            values,
            bins=bins,
            weights=np.ones(len(values)) / len(values),
            alpha=0.5,
            label=label,
        )
        ecdf_axis.ecdf(values, label=label)
    for axis in (histogram_axis, ecdf_axis):
        axis.set_xlabel("Прогноз цены, GBP")
        axis.set_ylabel("Доля объектов")
        axis.legend()
        axis.grid(axis="y", alpha=0.2)

    with histogram_column:
        st.subheader("Распределение прогнозов")
        st.pyplot(
            histogram,
            alt="Гистограммы базовой и новой выборок с общими границами интервалов",
        )
        st.caption("Общие интервалы на всём диапазоне; доля рассчитана от размера каждой выборки.")
    with ecdf_column:
        st.subheader("Накопленное распределение")
        st.pyplot(
            ecdf,
            alt="Доля прогнозов, не превышающих цену на горизонтальной оси, для обеих выборок",
        )
        st.caption("Для каждой цены показана доля прогнозов, не превышающих её.")

    mean_delta = summaries.loc["mean", "Новая"] - summaries.loc["mean", "Базовая"]
    median_delta = summaries.loc["median", "Новая"] - summaries.loc["median", "Базовая"]
    st.write(f"Новая − базовая: среднее {mean_delta:+.2f} GBP; медиана {median_delta:+.2f} GBP.")
    st.caption("Сдвиг распределения прогнозов сам по себе не доказывает изменение качества модели.")


if __name__ == "__main__":
    main()
