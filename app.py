"""Streamlit app for exploring the Dry Bean dataset and classifying beans.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from train import MODEL_DIR, load_beans, main as train_model

st.set_page_config(page_title="Bean Classifier", page_icon="🫘", layout="wide")


@st.cache_data
def get_beans():
    return load_beans()


@st.cache_resource
def get_model():
    if not (MODEL_DIR / "bean_svm.joblib").exists():
        with st.spinner("Training model for the first time..."):
            train_model()
    model = joblib.load(MODEL_DIR / "bean_svm.joblib")
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
    return model, metrics


beans = get_beans()
model, metrics = get_model()
features = [c for c in beans.columns if c != "Class"]
classes = metrics["classes"]

st.title("🫘 Dry Bean Classifier")
st.caption(
    "13,611 beans of 7 varieties, each described by 16 shape measurements taken from images "
    "(Koklu & Ozkan, 2020)."
)

predict_tab, explore_tab, model_tab = st.tabs(["Classify a bean", "Explore the data", "Model performance"])

# ---------------------------------------------------------------- classify
with predict_tab:
    st.subheader("Classify a bean")

    mode = st.radio("Input", ["Enter measurements", "Upload a CSV"], horizontal=True)

    if mode == "Enter measurements":
        st.write(
            "Start from a real bean in the dataset, then change any measurement. "
            "The prediction updates as you edit."
        )
        c1, c2 = st.columns([1, 1])
        start_class = c1.selectbox("Start from a bean of type", sorted(beans["Class"].unique()))
        if c2.button("Pick another random bean") or "sample_seed" not in st.session_state:
            st.session_state.sample_seed = pd.Timestamp.now().value % 100_000
        sample = beans[beans["Class"] == start_class].sample(1, random_state=st.session_state.sample_seed).iloc[0]

        values = {}
        cols = st.columns(4)
        for i, f in enumerate(features):
            lo, hi = float(beans[f].min()), float(beans[f].max())
            values[f] = cols[i % 4].number_input(
                f, min_value=lo, max_value=hi, value=float(sample[f]),
                step=(hi - lo) / 100,  # a sensible step size for each feature's range
                format="%.6f" if hi < 10 else "%.2f",
                key=f"{f}-{start_class}-{st.session_state.sample_seed}",
            )

        row = pd.DataFrame([values])
        probs = pd.Series(model.predict_proba(row)[0], index=model.classes_).sort_values(ascending=False)
        top = probs.index[0]

        st.divider()
        m1, m2 = st.columns([1, 2])
        m1.metric("Predicted type", top, f"{probs.iloc[0]:.0%} confident", delta_color="off")
        if top == start_class:
            m1.success(f"Matches the starting bean ({start_class}).")
        else:
            m1.warning(f"The starting bean was {start_class}.")
        fig = px.bar(probs[::-1], orientation="h", labels={"value": "probability", "index": ""})
        fig.update_layout(showlegend=False, height=300, margin=dict(l=0, r=0, t=10, b=0))
        fig.update_xaxes(range=[0, 1], tickformat=".0%")
        m2.plotly_chart(fig, use_container_width=True)

    else:
        st.write(f"Upload a CSV with these columns: `{', '.join(features)}`. A `Class` column is optional.")
        file = st.file_uploader("CSV file", type="csv")
        if file:
            df = pd.read_csv(file, encoding="utf-8-sig")
            missing = [f for f in features if f not in df.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                probs = model.predict_proba(df[features])
                out = df.copy()
                out.insert(0, "Predicted", model.predict(df[features]))
                out.insert(1, "Confidence", probs.max(axis=1).round(3))
                if "Class" in df.columns:
                    st.metric("Accuracy on this file", f"{(out['Predicted'] == df['Class']).mean():.1%}")
                st.dataframe(out, use_container_width=True)
                st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")

# ---------------------------------------------------------------- explore
with explore_tab:
    st.subheader("Beans per type")
    counts = beans["Class"].value_counts()
    fig = px.bar(counts, labels={"value": "beans", "Class": ""})
    fig.update_layout(showlegend=False, height=300, margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Compare two measurements")
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("X axis", features, index=features.index("MajorAxisLength"))
    y = c2.selectbox("Y axis", features, index=features.index("MinorAxisLength"))
    n = c3.slider("Beans per type to plot", 50, 1000, 300, step=50)
    sample = beans.groupby("Class").sample(n=n, replace=True, random_state=1).drop_duplicates()
    fig = px.scatter(sample, x=x, y=y, color="Class", opacity=0.6, height=500,
                     category_orders={"Class": classes},
                     color_discrete_sequence=px.colors.qualitative.Bold)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Average measurements per type")
    st.dataframe(beans.groupby("Class").mean(numeric_only=True), use_container_width=True)

    st.subheader("How the measurements relate")
    corr = beans[features].corr()
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, height=650)
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- model
with model_tab:
    st.subheader("Model performance")
    st.write(
        "A linear support vector machine trained on all 16 measurements (scaled). "
        f"Trained on {metrics['n_train']:,} beans and tested on {metrics['n_test']:,} it never saw."
    )
    st.metric("Test accuracy", f"{metrics['accuracy']:.1%}")

    report = pd.DataFrame(metrics["report"]).T.loc[classes, ["precision", "recall", "f1-score", "support"]]
    st.dataframe(report.style.format({"precision": "{:.2f}", "recall": "{:.2f}",
                                      "f1-score": "{:.2f}", "support": "{:.0f}"}),
                 use_container_width=True)

    st.subheader("Confusion matrix")
    st.caption("Rows are the true type, columns the predicted type. Off-diagonal cells are mistakes.")
    cm = pd.DataFrame(metrics["confusion_matrix"], index=classes, columns=classes)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted", "y": "True"}, height=550)
    st.plotly_chart(fig, use_container_width=True)
