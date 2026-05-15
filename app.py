import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import plotly.express as px
from openai import OpenAI
import os

from utils.gauge import risk_gauge
from utils.ml_helper import preprocess, predict

# ---------------- CONFIG ----------------
st.set_page_config(page_title="SAP Risk AI", layout="wide")

st.title("🚀 AI-Powered SAP Transport Risk Decision Intelligence & Analytics Platform")
st.caption("📊 Enterprise-grade AI-driven insights for proactive SAP transport risk management")

# ✅ LLM
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------------- LOAD MODEL ----------------
try:
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)
except:
    st.error("⚠ Model not found. Please train the model.")
    st.stop()

# ---------------- PNG EXPORT UTILITY ----------------
def save_chart(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    buffer.seek(0)
    plt.close(fig)
    return buffer

# ---------------- FILE UPLOAD ----------------
st.sidebar.header("📂 Upload Data")

uploaded_files = st.sidebar.file_uploader(
    "Upload CSV file(s)",
    type=["csv"],
    accept_multiple_files=True
)

if uploaded_files:

    df = pd.concat([pd.read_csv(f) for f in uploaded_files], ignore_index=True)

    st.success("✅ Dataset loaded successfully")
    st.dataframe(df.head())

    df_original = df.copy()

    # ---------------- ML ----------------
    df = preprocess(df)
    df_original['Predicted Risk'] = predict(model, df)

    # ---------------- FILTERS ----------------
    st.sidebar.header("🔍 Filters")

    tid = st.sidebar.text_input("🔎 Transport ID")

    module_filter = st.sidebar.multiselect(
        "📦 Module",
        df_original['module'].unique(),
        default=df_original['module'].unique()
    )

    risk_filter = st.sidebar.multiselect(
        "⚠ Risk Level",
        df_original['Predicted Risk'].unique(),
        default=df_original['Predicted Risk'].unique()
    )

    filtered_df = df_original.copy()

    if tid:
        filtered_df = filtered_df[
            filtered_df['transport_id'].astype(str).str.contains(tid)
        ]

    if module_filter:
        filtered_df = filtered_df[filtered_df['module'].isin(module_filter)]

    if risk_filter:
        filtered_df = filtered_df[filtered_df['Predicted Risk'].isin(risk_filter)]

    # ---------------- TABS ----------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Dashboard",
        "📄 Data Explorer",
        "🤖 AI Insights",
        "⚡ Manual Prediction"
    ])

    # ================= DASHBOARD =================
    with tab1:

        st.subheader("📊 Business Dashboard")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Transports", len(filtered_df))
        col2.metric("High Risk %",
                    round((filtered_df['Predicted Risk']=="HIGH").mean()*100,2))
        col3.metric("Modules", filtered_df['module'].nunique())

        st.divider()

        # ✅ OVERALL GAUGE
        if not filtered_df.empty:
            high = (filtered_df['Predicted Risk']=="HIGH").sum()
            total = len(filtered_df)
            percent = int((high/total)*100)

            color = "#ff4d4d" if percent > 70 else "#f1c40f" if percent > 40 else "#2ecc71"
            st.markdown(risk_gauge(percent, color), unsafe_allow_html=True)

        st.divider()

        # ✅ MODULE GAUGES (FIXED 🔥)
        st.markdown("### 📦 Module Risk Indicators")

        modules = filtered_df['module'].unique()
        cols = st.columns(len(modules))

        for i, mod in enumerate(modules):
            mod_df = filtered_df[filtered_df['module'] == mod]

            high_count = (mod_df['Predicted Risk']=="HIGH").sum()
            total = len(mod_df)

            percent_mod = int((high_count / total) * 100) if total > 0 else 0
            color_mod = "#ff4d4d" if percent_mod > 70 else "#f1c40f" if percent_mod > 40 else "#2ecc71"

            with cols[i]:
                st.markdown(f"**{mod}**")
                st.markdown(risk_gauge(percent_mod, color_mod), unsafe_allow_html=True)

        st.divider()

        st.subheader("📊 Analytics")

        col1, col2 = st.columns(2)
        col3, col4 = st.columns(2)

        # Chart 1
        # -------- Chart 1: Risk Distribution --------
        with col1:
            fig1 = px.bar(filtered_df, x="Predicted Risk", title="Risk Distribution")
            st.plotly_chart(fig1)

            mfig1 = plt.figure()
            sns.countplot(x='Predicted Risk', data=filtered_df)
            st.download_button("📥 Download Risk Chart", save_chart(mfig1), "risk.png")


        # -------- Chart 2: Module vs Risk --------
        with col2:
            fig2 = px.bar(filtered_df, x="module", color="Predicted Risk", title="Module vs Risk")
            st.plotly_chart(fig2)

            mfig2 = plt.figure()
            sns.countplot(x='module', hue='Predicted Risk', data=filtered_df)
            st.download_button("📥 Download Module Chart", save_chart(mfig2), "module_vs_risk.png")


        # -------- Chart 3: Clustered (Group) --------
        with col3:
            fig3 = px.histogram(
                filtered_df,
                x="module",
                color="Predicted Risk",
                barmode="group",
                title="Clustered Risk Analysis"
            )
            st.plotly_chart(fig3)

            mfig3 = plt.figure()
            sns.countplot(x='module', data=filtered_df)
            st.download_button("📥 Download Clustered Chart", save_chart(mfig3), "clustered.png")


        # -------- Chart 4: Stacked --------
        with col4:
            fig4 = px.histogram(
                filtered_df,
                x="module",
                color="Predicted Risk",
                barmode="stack",
                title="Stacked Risk Composition"
            )
            st.plotly_chart(fig4)

            mfig4 = plt.figure()
            sns.countplot(x='Predicted Risk', data=filtered_df)
            st.download_button("📥 Download Stacked Chart", save_chart(mfig4), "stacked.png")

                

            

        # ✅ ALERT
        critical = filtered_df[
            (filtered_df['transport_stage']=="Production") &
            (filtered_df['Predicted Risk']=="HIGH")
        ]

        if not critical.empty:
            st.error(f"🚨 {len(critical)} HIGH-risk transports in PRODUCTION")

        # ✅ FULL ANALYTICS EXPORT
        st.markdown("### 📥 Download Full Analytics")

        st.download_button(
            "📥 Download Analytics CSV",
            data=filtered_df.to_csv(index=False),
            file_name="sap_transport_analytics.csv",
            mime="text/csv"
        )

    # ================= DATA =================
    with tab2:

        st.dataframe(filtered_df)

        st.download_button("📥 Full Data",
                           df_original.to_csv(index=False), "full.csv")

        st.download_button("📥 Filtered Data",
                           filtered_df.to_csv(index=False), "filtered.csv")

    # ================= AI =================
    with tab3:

        st.subheader("🧠 AI Explanation")

        if not filtered_df.empty:
            row = filtered_df.iloc[0]

            st.write(f"Transport: {row['transport_id']}")
            st.write(f"Risk: {row['Predicted Risk']}")

            if st.button("🔍 Generate AI Insight"):

                prompt = f"""
                SAP Transport Analysis:

                Module: {row['module']}
                Risk: {row['Predicted Risk']}
                Stage: {row['transport_stage']}

                Explain cause, impact, recommendation.
                """

                try:
                    res = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role":"user","content":prompt}]
                    )
                    st.write(res.choices[0].message.content)
                except:
                    st.warning("LLM error")

        st.divider()

        st.subheader("💬 Ask AI")

        query = st.text_input("Ask something…")

        if query:
            try:
                res = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role":"user","content":query}]
                )
                st.write(res.choices[0].message.content)
            except:
                st.warning("Chat error")

    # ================= MANUAL =================
    with tab4:

        st.subheader("⚡ Real-Time Prediction")

        c1, c2 = st.columns(2)

        with c1:
            module = st.selectbox("Module", ["FI","MM","SD","HR"])
            objects = st.number_input("Objects Changed", 1, 10, 3)
            lines = st.number_input("Lines Changed", 1, 500, 100)
            conflicts = st.number_input("Conflicts", 0, 5, 1)

        with c2:
            failures = st.number_input("Failures", 0, 5, 1)
            stage = st.selectbox("Stage", ["Development","Quality","Production"])
            status = st.selectbox("Status", ["Approved","Pending","Rejected"])

        if st.button("🔮 Predict Risk"):

            new_df = pd.DataFrame([{
                "module": module,
                "objects_changed": objects,
                "lines_changed": lines,
                "conflicts": conflicts,
                "history_failures": failures,
                "transport_stage": stage,
                "change_request_status": status
            }])

            pred = predict(model, preprocess(new_df))[0]

            st.success(f"Predicted Risk: {pred}")

            percent = 90 if pred=="HIGH" else 60 if pred=="MEDIUM" else 30
            color = "#ff4d4d" if pred=="HIGH" else "#f1c40f" if pred=="MEDIUM" else "#2ecc71"

            st.markdown(risk_gauge(percent, color), unsafe_allow_html=True)

            fig = px.bar(
                x=["Lines","Conflicts","Failures"],
                y=[lines, conflicts, failures]
            )
            st.plotly_chart(fig)

            pfig = plt.figure()
            plt.bar(["Lines","Conflicts","Failures"],
                    [lines, conflicts, failures])

            st.download_button("📥 Export Chart",
                               save_chart(pfig), "prediction.png")

            if stage == "Production" and pred == "HIGH":
                st.error("🚨 HIGH-RISK PRODUCTION TRANSPORT!")

else:
    st.info("Upload dataset to begin")