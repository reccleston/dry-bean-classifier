"""Streamlit app for exploring the Dry Bean dataset and classifying beans.

Run:  streamlit run app.py
"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from bean_image import CELL, bean_image
from features import FEATURES, tooltip
from train import MODEL_DIR, load_beans, main as train_model

st.set_page_config(page_title="Bean Classifier", page_icon="🫘", layout="wide")


@st.cache_data
def get_beans():
    return load_beans()


@st.cache_data(max_entries=200)
def draw_bean(major, minor, solidity):
    return bean_image(major, minor, solidity)


def _load_metrics():
    path = MODEL_DIR / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_resource
def get_model():
    # retrain if there is no model yet, or it was saved by an older train.py
    if not (MODEL_DIR / "bean_svm.joblib").exists() or "test_index" not in _load_metrics():
        with st.spinner("Training the model (first run only)..."):
            train_model()
    return joblib.load(MODEL_DIR / "bean_svm.joblib"), _load_metrics()


beans = get_beans()
model, metrics = get_model()
features = [c for c in beans.columns if c != "Class"]
classes = metrics["classes"]
test_beans = beans.loc[metrics["test_index"]]

GROUPS = {
    "Size": "Size measurements (pixels)",
    "Shape": "Shape measurements",
    "Shape factor": "Shape factors",
}


def glossary():
    for group, title in GROUPS.items():
        st.markdown(f"#### {title}")
        for name, f in FEATURES.items():
            if f["group"] == group:
                st.markdown(f"**{name}**: {f['short']}  \n<small>{f['detail']}</small>",
                            unsafe_allow_html=True)


st.title("🫘 Dry Bean Classifier")
st.caption(
    "13,611 beans of 7 varieties, each described by 16 shape measurements taken from photos "
    "(Koklu & Ozkan, 2020)."
)

predict_tab, explore_tab, model_tab, glossary_tab = st.tabs(
    ["Classify a bean", "Explore the data", "Model performance", "What the measurements mean"]
)

# ---------------------------------------------------------------- classify
with predict_tab:
    mode = st.radio("Input", ["One bean", "Upload a CSV of beans"], horizontal=True, label_visibility="collapsed")

    if mode == "One bean":
        st.info(
            "**How this works**\n\n"
            "1. Choose a bean type. The app loads the 16 measurements of a **real bean of that type** that the "
            "model was **never trained on**, or the **average** bean of that type.\n"
            "2. The model sees only the 16 numbers, not the type you chose, and guesses which type the bean is.\n"
            "3. The chart shows how confident the model is in each of the 7 types, next to a pixel picture "
            "of the bean drawn from its measurements.\n\n"
            "Edit any measurement to create a hypothetical bean and watch the prediction change. "
            "Many measurements are calculated from each other, so changing just one can barely move the "
            "prediction. Try changing related ones together, such as AspectRation, Eccentricity and "
            "Compactness for a longer bean. "
            "Hover over the **?** next to a measurement to see what it means.",
            icon="💡",
        )

        c1, c2, c3 = st.columns([1, 1.4, 1])
        bean_type = c1.selectbox("Bean type", sorted(beans["Class"].unique()))
        source = c2.radio("Start from", ["A real bean the model never saw", "The average bean of this type"])
        real = source.startswith("A real")

        # remember which bean is loaded; pick a new one when the type changes or the button is pressed
        state = st.session_state
        state.setdefault("nonce", 0)
        new_bean = c3.button("🎲 Pick another bean", disabled=not real, use_container_width=True)
        reset = c3.button("↺ Reset measurements", use_container_width=True)
        if new_bean or state.get("bean_type") != bean_type or "bean_idx" not in state:
            pool = test_beans.index[test_beans["Class"] == bean_type]
            state.bean_idx = int(np.random.default_rng().choice(pool))
            state.bean_type = bean_type
            state.nonce += 1
        if reset:
            state.nonce += 1

        if real:
            start = beans.loc[state.bean_idx, features]
            st.caption(f"Loaded bean #{state.bean_idx} from the dataset. Its true type is **{bean_type}**.")
        else:
            start = beans.loc[beans["Class"] == bean_type, features].mean()
            st.caption(f"Loaded the average of all {(beans['Class'] == bean_type).sum():,} {bean_type} beans.")

        values = {}
        for group, title in GROUPS.items():
            st.markdown(f"**{title}**")
            names = [n for n in features if FEATURES[n]["group"] == group]
            cols = st.columns(4)
            for i, f in enumerate(names):
                lo, hi = float(beans[f].min()), float(beans[f].max())
                values[f] = cols[i % 4].number_input(
                    f, min_value=lo, max_value=hi, value=float(np.clip(start[f], lo, hi)),
                    step=(hi - lo) / 100,  # a sensible step size for each feature's range
                    format="%.6f" if hi < 10 else "%.2f",
                    help=tooltip(f),
                    key=f"{f}-{source}-{state.bean_type}-{state.nonce}",
                )

        row = pd.DataFrame([values])[features]
        edited = not np.allclose(row.iloc[0].to_numpy(), start.to_numpy(), rtol=1e-6)
        probs = pd.Series(model.predict_proba(row)[0], index=model.classes_)
        top = probs.idxmax()

        st.divider()
        pic, m1, m2 = st.columns([1.3, 1, 2])
        pic.image(draw_bean(values["MajorAxisLength"], values["MinorAxisLength"], values["Solidity"]),
                  caption="This bean", use_container_width=True)
        m1.metric("Model's prediction", top, f"{probs[top]:.0%} confident", delta_color="off")
        if edited:
            m1.info(f"You've edited the measurements, so this is now a hypothetical bean. "
                    f"It started as a {bean_type}.")
        elif top == bean_type:
            m1.success(f"Correct. This bean really is a {bean_type}.")
        else:
            m1.error(f"Wrong. This bean is really a {bean_type}.")

        chart = probs.sort_values().rename("confidence").to_frame()
        chart["bar"] = np.where(chart.index == bean_type,
                                "Type you started from" if edited else "True type", "Other types")
        fig = px.bar(chart, x="confidence", y=chart.index, color="bar", orientation="h",
                     text=chart["confidence"].map("{:.0%}".format),
                     color_discrete_map={"True type": "#2a9d8f", "Type you started from": "#2a9d8f",
                                         "Other types": "#adb5bd"},
                     title="Model confidence for each type",
                     labels={"confidence": "", "y": "", "bar": ""})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(height=330, margin=dict(l=0, r=40, t=40, b=0),
                          legend=dict(orientation="h", y=-0.12))
        fig.update_xaxes(range=[0, 1], tickformat=".0%")
        fig.update_yaxes(title=None)
        m2.plotly_chart(fig, use_container_width=True)

        st.caption(
            "**About the picture:** it's drawn from the bean's length (MajorAxisLength), width "
            "(MinorAxisLength) and Solidity, which sets how deep the dent in its side is. "
            f"Each square is {CELL}×{CELL} pixels of the original photo, and every bean is drawn at the same "
            "scale, so you can compare sizes. The model never sees the picture, only the 16 numbers."
        )
        with st.expander("Compare with the average bean of each type", expanded=True):
            avg = beans.groupby("Class")[features].mean()
            cols = st.columns(len(avg))
            for col, (name, r) in zip(cols, avg.iterrows()):
                label = f"**{name}**" + (" (prediction)" if name == top else "")
                col.image(draw_bean(r["MajorAxisLength"], r["MinorAxisLength"], r["Solidity"]),
                          use_container_width=True)
                col.markdown(label)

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
                out.insert(0, "Predicted", model.classes_[probs.argmax(axis=1)])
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
    st.caption(f"**{x}**: {FEATURES[x]['short']}  \n**{y}**: {FEATURES[y]['short']}")
    sample = beans.groupby("Class").sample(n=n, replace=True, random_state=1).drop_duplicates()
    fig = px.scatter(sample, x=x, y=y, color="Class", opacity=0.6, height=500,
                     category_orders={"Class": classes},
                     color_discrete_sequence=px.colors.qualitative.Bold)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Average measurements per type")
    st.dataframe(beans.groupby("Class").mean(numeric_only=True), use_container_width=True)

    st.subheader("How the measurements relate")
    st.caption("1 = always rise together, −1 = one rises as the other falls, 0 = unrelated.")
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
    st.caption("**Precision**: when the model says a type, how often it's right. "
               "**Recall**: of the beans of that type, how many it found. "
               "**Support**: how many test beans of that type there were.")

    st.subheader("Confusion matrix")
    st.caption("Rows are the true type, columns the predicted type. Off-diagonal cells are mistakes.")
    cm = pd.DataFrame(metrics["confusion_matrix"], index=classes, columns=classes)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted", "y": "True"}, height=550)
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- glossary
with glossary_tab:
    st.subheader("What the 16 measurements mean")
    st.write(
        "Each bean was photographed on its own, and its outline was traced. Every measurement comes from "
        "that outline, so lengths are in **pixels** and areas in **pixels²**. "
        "In the formulas, A = Area, P = Perimeter, L = MajorAxisLength and l = MinorAxisLength."
    )
    st.markdown(
        "- **Size** measurements say how big the bean is.\n"
        "- **Shape** measurements are ratios, so they describe the outline regardless of size: "
        "how long, round or dented it is.\n"
        "- **Shape factors** mix size and shape. The original paper uses them without naming what they "
        "capture; the descriptions below come from their formulas."
    )
    glossary()
