import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "rf_churn_model.pkl"
    return joblib.load(model_path)


artifact = load_model()

model = artifact["model"]
features = artifact["features"]
threshold = artifact["threshold"]
schema = artifact["input_schema"]

st.title("Telecom Churn Decision Support System")
st.write(
    "Analyze customer information and identify "
    "customers who may leave the telecom company."
)

st.divider()
st.subheader("Customer Information")

values = {}

with st.form("customer_form"):

    columns = st.columns(3)

    for i, feature in enumerate(features):

        settings = schema[feature]
        column = columns[i % 3]

        with column:

            if settings["options"] is not None:

                options = settings["options"]
                default_index = min(
                    range(len(options)),
                    key=lambda index: abs(
                        options[index] - settings["default"]
                    )
                )

                values[feature] = st.selectbox(
                    feature,
                    options=options,
                    index=default_index
                )

            elif settings["is_integer"]:

                values[feature] = st.number_input(
                    feature,
                    min_value=int(settings["min"]),
                    max_value=int(settings["max"]),
                    value=int(settings["default"]),
                    step=1
                )

            else:

                values[feature] = st.number_input(
                    feature,
                    min_value=float(settings["min"]),
                    max_value=float(settings["max"]),
                    value=float(settings["default"]),
                    step=0.001,
                    format="%.3f"
                )

    submitted = st.form_submit_button(
        "Analyze Customer",
        type="primary"
    )

if submitted:

    customer = pd.DataFrame(
        [values],
        columns=features
    )

    score = float(model.predict_proba(customer)[0, 1])
    prediction = int(score >= threshold)

    st.divider()
    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Risk Score",
        f"{score:.3f}"
    )

    col2.metric(
        "Decision Threshold",
        f"{threshold:.2f}"
    )

    col3.metric(
        "Prediction",
        "Churn" if prediction else "Stay"
    )

    st.progress(score)

    if prediction == 1:

        st.warning("Customer flagged as at risk of churn.")

        st.subheader("Recommended Actions")

        st.write(
            """
            - Contact the customer proactively.
            - Review complaints and service issues.
            - Assess suitable retention offers.
            """
        )

    else:

        st.success("Customer classified as likely to stay.")

        st.subheader("Recommended Actions")

        st.write(
            """
            - Maintain regular customer service.
            - Monitor future usage changes.
            """
        )

    st.caption(
        "The model score is uncalibrated and should be "
        "interpreted as a decision-support score. "
        "Predictions may be incorrect."
    )