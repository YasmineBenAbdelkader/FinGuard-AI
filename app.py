
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from predictor import predict_transaction, explain_transaction
from rag_engine import ask_aml_copilot


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "transactions.csv"

REQUIRED_COLUMNS = [
    "transaction_id",
    "amount",
    "sender_country",
    "receiver_country",
    "hour",
    "operation_type",
    "customer_age_days",
    "historical_tx_count",
    "avg_customer_amount",
    "is_new_beneficiary",
    "failed_attempts_24h",
    "channel",
    "is_fraud",
]

st.set_page_config(
    page_title="FinGuard-AI | Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CUSTOM CSS - DARK FINTECH THEME
# ============================================================

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0B1120;
            color: #E2E8F0;
        }

        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: #0B1120;
        }

        [data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #263449;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label {
            color: #E2E8F0 !important;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: #CBD5E1 !important;
        }

        [data-testid="stSidebar"] [data-testid="stAlert"] {
            background-color: #12332D !important;
            border: 1px solid #226B52 !important;
            border-radius: 8px;
        }

        [data-testid="stSidebar"] [data-testid="stAlert"] p {
            color: #A7F3D0 !important;
            font-weight: 600;
        }

        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4 {
            color: #F8FAFC !important;
        }

        .stApp p,
        .stApp label {
            color: #CBD5E1;
        }

        .main-title {
            font-size: 30px;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 5px;
        }

        .subtitle {
            color: #94A3B8;
            font-size: 14px;
            margin-bottom: 25px;
        }

        div[data-testid="stMetric"] {
            background-color: #151F32;
            border: 1px solid #263449;
            padding: 18px;
            border-radius: 12px;
        }

        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] p {
            color: #94A3B8 !important;
        }

        div[data-testid="stMetricValue"] {
            color: #F8FAFC !important;
        }

        div[data-testid="stMetricDelta"] {
            color: #94A3B8 !important;
        }

        .stButton button {
            background-color: #2563EB;
            color: #FFFFFF !important;
            border: 1px solid #2563EB;
            border-radius: 8px;
            font-weight: 600;
        }

        .stButton button:hover {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
            color: #FFFFFF !important;
        }

        .stTextInput input,
        .stNumberInput input,
        .stSelectbox div[data-baseweb="select"] {
            background-color: #151F32;
            color: #F8FAFC !important;
        }

        [data-testid="stSidebar"] .stRadio label {
            color: #E2E8F0 !important;
        }

        [data-testid="stExpander"] {
            background-color: #111827;
            border: 1px solid #263449;
            border-radius: 10px;
        }

        hr {
            border-color: #263449;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. DATA LOADING AND VALIDATION
# ============================================================

@st.cache_data
def load_transactions():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    if data.empty:
        raise ValueError(
            "The transaction dataset is empty."
        )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    if data["is_fraud"].isna().any():
        raise ValueError(
            "Missing values detected in is_fraud."
        )

    if not data["is_fraud"].isin([0, 1]).all():
        raise ValueError(
            "is_fraud must contain only 0 and 1."
        )

    return data


try:
    df = load_transactions()

except Exception as error:
    st.error(f"Dataset loading failed: {error}")
    st.stop()


# ============================================================
# 4. REUSABLE PAGE HEADER
# ============================================================

def page_header(title: str, subtitle: str):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 5. PLOTLY CHART THEME
# ============================================================

def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font=dict(
            family="Arial, sans-serif",
            size=12,
            color="#CBD5E1",
        ),
        title=dict(
            font=dict(
                size=17,
                color="#F8FAFC",
            )
        ),
        legend=dict(
            font=dict(
                color="#CBD5E1",
                size=11,
            )
        ),
        xaxis=dict(
            title_font=dict(color="#CBD5E1"),
            tickfont=dict(color="#94A3B8"),
            gridcolor="#263449",
            zerolinecolor="#263449",
        ),
        yaxis=dict(
            title_font=dict(color="#CBD5E1"),
            tickfont=dict(color="#94A3B8"),
            gridcolor="#263449",
            zerolinecolor="#263449",
        ),
        margin=dict(
            l=20,
            r=20,
            t=65,
            b=40,
        ),
    )

    return fig


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <h2 style="color:#F8FAFC;">
            🛡️ FinGuard-AI
        </h2>

        <p style="
            color:#94A3B8;
            font-size:12px;
            letter-spacing:1px;
        ">
            FINANCIAL CRIME INTELLIGENCE
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Transaction Analysis",
            "AML Copilot",
            "Model Monitoring",
        ],
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.success("Dataset loaded")
    st.success("Fraud model loaded")
    st.success("AML knowledge base loaded")

    st.divider()

    st.caption("FinGuard-AI | Portfolio Project")
    st.caption("Synthetic data – Demonstration only")


# ============================================================
# PAGE 1: FINANCIAL RISK OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "Financial Risk Overview",
        "Transaction monitoring and synthetic fraud analytics",
    )

    # KPI CALCULATIONS

    total_transactions = len(df)
    fraud_count = int(df["is_fraud"].sum())
    normal_count = total_transactions - fraud_count

    fraud_rate = (
        fraud_count / total_transactions * 100
        if total_transactions > 0
        else 0
    )

    avg_amount = df["amount"].mean()
    total_volume = df["amount"].sum()

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}",
    )

    col2.metric(
        "Synthetic Fraud Cases",
        f"{fraud_count:,}",
    )

    col3.metric(
        "Synthetic Fraud Rate",
        f"{fraud_rate:.2f}%",
    )

    col4.metric(
        "Average Transaction",
        f"{avg_amount:,.2f}",
    )

    st.write("")

    st.metric(
        "Total Transaction Volume",
        f"{total_volume:,.2f}",
    )

    st.write("")

    # CHART 1: FRAUD DISTRIBUTION

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Transaction Distribution")

        distribution = pd.DataFrame({
            "Category": ["Normal", "Fraud"],
            "Count": [normal_count, fraud_count],
        })

        fig = px.pie(
            distribution,
            names="Category",
            values="Count",
            hole=0.65,
            color="Category",
            color_discrete_map={
                "Normal": "#6366F1",
                "Fraud": "#EF4444",
            },
            title="Normal vs Fraud Transactions",
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent",
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
        )

    # CHART 2: FRAUD BY OPERATION TYPE

    with col2:

        st.markdown("### Fraud by Operation Type")

        operation_stats = (
            df.groupby("operation_type")["is_fraud"]
            .mean()
            .mul(100)
            .reset_index(name="fraud_rate")
            .sort_values("fraud_rate", ascending=True)
        )

        fig = px.bar(
            operation_stats,
            x="fraud_rate",
            y="operation_type",
            orientation="h",
            color="fraud_rate",
            color_continuous_scale="Blues",
            labels={
                "fraud_rate": "Fraud Rate (%)",
                "operation_type": "Operation Type",
            },
            title="Synthetic Fraud Rate by Operation",
        )

        fig.update_layout(
            coloraxis_showscale=False,
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
        )

    # CHART 3: TRANSACTION AMOUNT DISTRIBUTION

    st.markdown("### Transaction Amount Analysis")

    fig = px.histogram(
        df,
        x="amount",
        color="is_fraud",
        nbins=40,
        barmode="overlay",
        opacity=0.8,
        color_discrete_map={
            0: "#6366F1",
            1: "#EF4444",
        },
        labels={
            "amount": "Transaction Amount",
            "is_fraud": "Synthetic Fraud Label",
        },
        title="Transaction Amount Distribution",
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True,
    )

    # CHART 4: FRAUD BY HOUR

    st.markdown("### Transaction Activity by Hour")

    hourly_stats = (
        df.groupby("hour")["is_fraud"]
        .mean()
        .mul(100)
        .reset_index(name="fraud_rate")
    )

    fig = px.line(
        hourly_stats,
        x="hour",
        y="fraud_rate",
        markers=True,
        labels={
            "hour": "Hour of Day",
            "fraud_rate": "Synthetic Fraud Rate (%)",
        },
        title="Synthetic Fraud Rate by Transaction Hour",
    )

    fig.update_traces(
        line=dict(color="#3B82F6", width=3),
        marker=dict(size=8),
    )

    fig.update_layout(
        xaxis=dict(dtick=1),
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True,
    )

    st.info(
        "All displayed fraud labels and statistics come from "
        "a synthetic demonstration dataset. They do not "
        "represent real banking activity."
    )


# ============================================================
# PAGE 2: TRANSACTION ANALYSIS
# ============================================================

elif page == "Transaction Analysis":

    page_header(
        "Transaction Analysis",
        "Analyze individual transactions using XGBoost and TreeSHAP",
    )

    # TRANSACTION SELECTION

    selected_id = st.selectbox(
        "Select a transaction",
        options=df["transaction_id"].tolist(),
    )

    selected_transaction = df[
        df["transaction_id"] == selected_id
    ].iloc[0]

    transaction_data = selected_transaction.drop(
        labels=["transaction_id", "is_fraud"]
    ).to_dict()

    # TRANSACTION DETAILS

    st.markdown("### Transaction Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transaction Amount",
        f"{selected_transaction['amount']:,.2f}",
    )

    col2.metric(
        "Sender Country",
        selected_transaction["sender_country"],
    )

    col3.metric(
        "Receiver Country",
        selected_transaction["receiver_country"],
    )

    with st.expander("View transaction details"):

        details = selected_transaction.drop(
            labels=["is_fraud"]
        ).to_frame(name="Value")

        st.dataframe(
            details,
            use_container_width=True,
        )

    st.divider()

    # RUN PREDICTION AND EXPLANATION

    if st.button(
        "Analyze Transaction",
        type="primary",
        use_container_width=True,
    ):

        try:

            # 1. Fraud prediction

            result = predict_transaction(
                transaction_data
            )

            # 2. TreeSHAP explanation

            explanation = explain_transaction(
                transaction_data,
                top_n=5,
            )

            # MODEL ANALYSIS

            st.markdown("### Model Analysis")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Fraud Score",
                f"{result['fraud_probability']:.2%}",
            )

            col2.metric(
                "Prediction",
                result["prediction"],
            )

            col3.metric(
                "Risk Level",
                result["risk_level"],
            )

            st.progress(
                float(result["fraud_probability"])
            )

            st.caption(
                f"Decision threshold: {result['threshold']:.2%}"
            )

            if result["risk_level"] == "HIGH":

                st.error(
                    "High risk score – Further review recommended."
                )

            elif result["risk_level"] == "MEDIUM":

                st.warning(
                    "Medium risk score – Review recommended."
                )

            else:

                st.success("Low risk score.")

            # TREE SHAP EXPLAINABILITY

            st.divider()

            st.markdown("### Prediction Explainability")

            st.write(
                "These are the five encoded model features with "
                "the largest absolute contributions to this prediction."
            )

            st.caption(
                "A positive contribution pushes the model output "
                "towards the fraud class; a negative contribution "
                "pushes it away from the fraud class. Contributions "
                "are in the model's raw output space, not percentage points."
            )

            shap_data = pd.DataFrame(
                explanation["top_features"]
            )

            if shap_data.empty:

                st.info(
                    "No feature contributions were returned."
                )

            else:

                # Readable feature names

                shap_data["display_name"] = (
                    shap_data["feature"]
                    .str.replace(
                        "numeric__", "",
                        regex=False
                    )
                    .str.replace(
                        "categorical__", "",
                        regex=False
                    )
                    .str.replace(
                        "_", " ",
                        regex=False
                    )
                    .str.title()
                )

                # Contribution direction

                shap_data["direction"] = shap_data[
                    "contribution"
                ].apply(
                    lambda value: (
                        "Increases fraud score"
                        if value > 0
                        else (
                            "Decreases fraud score"
                            if value < 0
                            else "Neutral"
                        )
                    )
                )

                # Sort contributions

                shap_data = shap_data.sort_values(
                    "contribution",
                    ascending=True,
                )

                # Horizontal contribution chart

                fig = px.bar(
                    shap_data,
                    x="contribution",
                    y="display_name",
                    orientation="h",
                    color="direction",
                    color_discrete_map={
                        "Increases fraud score": "#EF4444",
                        "Decreases fraud score": "#22C55E",
                        "Neutral": "#94A3B8",
                    },
                    text="contribution",
                    labels={
                        "contribution": "TreeSHAP contribution",
                        "display_name": "Model feature",
                        "direction": "Impact direction",
                    },
                    title="Top 5 TreeSHAP Contributions",
                )

                fig.update_traces(
                    texttemplate="%{x:.3f}",
                    textposition="outside",
                    cliponaxis=False,
                )

                fig.update_layout(
                    height=420,
                    xaxis_title=(
                        "Contribution (raw model output)"
                    ),
                    yaxis_title="",
                    legend_title="Impact direction",
                    xaxis=dict(
                        zeroline=True,
                        zerolinewidth=2,
                    ),
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True,
                )

                # CONTRIBUTION DETAILS

                st.markdown(
                    "### Feature Contribution Details"
                )

                display_df = shap_data[
                    [
                        "display_name",
                        "contribution",
                        "direction",
                    ]
                ].copy()

                display_df.columns = [
                    "Feature",
                    "Contribution",
                    "Impact",
                ]

                display_df["Contribution"] = (
                    display_df["Contribution"].map(
                        lambda value: f"{value:+.6f}"
                    )
                )

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    f"TreeSHAP base value: "
                    f"{explanation['base_value']:.6f}"
                )

            # DATASET REFERENCE LABEL

            st.divider()

            st.markdown("### Dataset Reference Label")

            actual_label = int(
                selected_transaction["is_fraud"]
            )

            if actual_label == 1:

                st.warning(
                    "Synthetic dataset label: FRAUD"
                )

            else:

                st.info(
                    "Synthetic dataset label: NORMAL"
                )

            st.caption(
                "The reference label is shown separately from the "
                "model prediction. It is not an explanation of the "
                "model decision."
            )

        except Exception as error:

            st.error(
                f"Transaction analysis failed: {error}"
            )

    st.info(
        "The model was trained on synthetic data. Its score is not "
        "a calibrated real-world fraud probability. TreeSHAP explains "
        "model behavior; it does not establish causality or prove fraud."
    )


# ============================================================
# PAGE 3: AML INVESTIGATION COPILOT
# ============================================================

elif page == "AML Copilot":

    page_header(
        "AML Investigation Copilot",
        "Ask questions about the AML/KYC demonstration knowledge base",
    )

    st.info(
        "This assistant currently uses retrieval-only RAG. "
        "It retrieves relevant document passages and their sources. "
        "It does not yet use an LLM to generate answers."
    )

    # CHAT HISTORY

    if "aml_messages" not in st.session_state:
        st.session_state.aml_messages = []

    for message in st.session_state.aml_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                citations = message.get(
                    "citations", []
                )

                if citations:

                    with st.expander(
                        "View source citations"
                    ):

                        for citation in citations:

                            st.markdown(
                                f"- **{citation['source']}** "
                                f"| {citation['section']}"
                            )

                chunks = message.get("chunks", [])

                if chunks:

                    with st.expander(
                        "Retrieved evidence"
                    ):

                        for chunk in chunks:

                            st.markdown(
                                f"**{chunk['source']}** "
                                f"– {chunk['section']}"
                            )

                            st.write(chunk["text"])

                            st.caption(
                                f"Similarity: "
                                f"{chunk['similarity']:.4f}"
                            )

    # CHAT INPUT

    question = st.chat_input(
        "Ask an AML/KYC question..."
    )

    if question:

        st.session_state.aml_messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching AML knowledge base..."
            ):

                try:

                    result = ask_aml_copilot(question)

                    answer = result["answer"]

                    st.markdown(answer)

                    citations = result.get(
                        "citations", []
                    )

                    if citations:

                        with st.expander(
                            "View source citations"
                        ):

                            for citation in citations:

                                st.markdown(
                                    f"- **{citation['source']}** "
                                    f"| {citation['section']}"
                                )

                    chunks = result.get(
                        "retrieved_chunks", []
                    )

                    if chunks:

                        with st.expander(
                            "Retrieved evidence"
                        ):

                            for chunk in chunks:

                                st.markdown(
                                    f"**{chunk['source']}** "
                                    f"– {chunk['section']}"
                                )

                                st.write(chunk["text"])

                                st.caption(
                                    f"Similarity: "
                                    f"{chunk['similarity']:.4f}"
                                )

                    st.session_state.aml_messages.append({
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "chunks": chunks,
                    })

                except Exception as error:

                    st.error(
                        f"AML Copilot error: {error}"
                    )


# ============================================================
# PAGE 4: MODEL MONITORING
# ============================================================

elif page == "Model Monitoring":

    page_header(
        "Model Monitoring",
        "Monitoring and model performance management",
    )

    st.warning(
        "The monitoring module is not implemented yet. "
        "This page will be connected to monitoring.py "
        "in the next development phase."
    )

    st.markdown("### Current Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset Size",
        f"{len(df):,}",
    )

    col2.metric(
        "Synthetic Fraud Labels",
        f"{int(df['is_fraud'].sum()):,}",
    )

    col3.metric(
        "Average Transaction",
        f"{df['amount'].mean():,.2f}",
    )

    st.markdown("### Planned Monitoring Capabilities")

    st.markdown(
        """
        - Prediction latency monitoring
        - Fraud score distribution
        - Population Stability Index (PSI)
        - Data drift detection
        - Prediction logging
        - Model performance tracking
        """
    )


# ============================================================
# 7. FOOTER
# ============================================================

st.divider()

st.caption(
    "FinGuard-AI | AI-powered Financial Crime Intelligence "
    "| Synthetic demonstration project"
)
