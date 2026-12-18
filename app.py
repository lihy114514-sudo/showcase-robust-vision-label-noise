from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import RESULTS_DIR

st.set_page_config(page_title="Robust Vision Under Label Noise", page_icon="camera", layout="wide")
st.title("Robust Vision Under Label Noise")
st.caption("Independent clean-room recreation using public Fashion-MNIST and CIFAR-10 sources. Metrics are controlled benchmark results, not deployment-performance claims.")

files = sorted(RESULTS_DIR.glob("*.json"))
if not files:
    st.info("Run `python run_experiment.py --max-train 5000 --max-test 1000` to generate a local experiment result.")
    st.stop()

all_results = [json.loads(path.read_text(encoding="utf-8")) for path in files]
comparison = pd.DataFrame(
    {
        "dataset": item["dataset"],
        "method": item["method"],
        "noise_rate": item["noise_rate"],
        "final_test_accuracy": item["history"][-1]["test_accuracy"],
        "epochs": len(item["history"]),
        "train_examples": item["train_examples"],
    }
    for item in all_results
)
st.subheader("Available experiment comparison")
st.plotly_chart(
    px.bar(
        comparison,
        x="method",
        y="final_test_accuracy",
        color="dataset",
        hover_data=["noise_rate", "epochs", "train_examples"],
        labels={"final_test_accuracy": "Final clean-test accuracy", "method": "Training method"},
        title="Final clean-test accuracy by completed run",
    ),
    use_container_width=True,
)

selected = st.selectbox("Experiment", files, format_func=lambda path: path.name)
result = json.loads(selected.read_text(encoding="utf-8"))
metrics = st.columns(4)
metrics[0].metric("Dataset", result["dataset"])
metrics[1].metric("Method", result["method"])
metrics[2].metric("Synthetic noise", f"{result['noise_rate']:.0%}")
metrics[3].metric("Final test accuracy", f"{result['history'][-1]['test_accuracy']:.1%}")
history = pd.DataFrame(result["history"])
left, right = st.columns(2)
with left:
    st.plotly_chart(px.line(history, x="epoch", y="test_accuracy", markers=True, title="Clean-test accuracy"), use_container_width=True)
with right:
    st.plotly_chart(px.line(history, x="epoch", y="train_loss", markers=True, title="Training loss"), use_container_width=True)
st.subheader("Observed-label transition matrix")
st.dataframe(pd.DataFrame(result["empirical_transition_matrix"]).round(3), use_container_width=True)
st.json({key: value for key, value in result.items() if key not in {"history", "theoretical_transition_matrix", "empirical_transition_matrix"}})
