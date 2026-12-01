import streamlit as st
import json
import joblib
import pandas as pd

st.set_page_config(page_title="AI-Powered Virtual CFO", layout="wide")

# --- Load all exported module data ---
def load_json(name):
    with open(f"dashboard_data/{name}.json") as f:
        return json.load(f)

m1 = load_json("module1")
m2 = load_json("module2")
m8 = load_json("module8")
m9 = load_json("module9")
m10 = load_json("module10")
m11 = load_json("module11")
m12 = load_json("module12")
m16 = load_json("module16")

# --- Sidebar navigation ---
st.sidebar.title("Virtual CFO Dashboard")
page = st.sidebar.radio("Navigate to:", [
       "Overview", "Upload Your Own Data", "Transaction Categorization", "Fraud Detection",
       "Financial Health", "Forecasting", "AR/AP Payment Risk",
       "Profitability", "What-If Simulator", "Ask the Assistant", "Security Log",
   ])
# --- OVERVIEW ---
if page == "Overview":
    st.title("AI-Powered Virtual CFO for SMEs")
    st.markdown("An ML-driven financial decision-support system covering all 13 planned functionalities.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Financial Health", f"{m8['total_score']}/100", m8['rating'])
    col2.metric("Fraud Flags (Real Data)", f"{m2['total_real_fraud']} confirmed")
    col3.metric("Categorization Accuracy", f"{m1['accuracy_real']*100:.1f}%")
    col4.metric("AR Payment-Risk AUC", f"{m11['real_auc']:.3f}")
    st.info("Use the sidebar to explore each module in detail.")

# --- MODULE 1 ---
elif page == "Upload Your Own Data":
    st.header("Upload Your Own Transaction Data")
    st.write("Upload a CSV with columns: `date, description, amount, direction` "
             "and see Categorization, Fraud Detection, Budget vs. Actual, Financial "
             "Health, the What-If Simulator, and the Assistant all react to your data.")
    st.caption("Note: AR/AP Payment Risk, Invoice OCR, Forecasting, and Profitability "
               "need more specific data formats and are not driven by this upload.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        user_df = pd.read_csv(uploaded_file)
        st.subheader("Preview of your data")
        st.dataframe(user_df.head(10), use_container_width=True)

        required_cols = {"description", "amount", "direction"}
        if not required_cols.issubset(user_df.columns):
            st.error(f"Your file is missing required columns. Needed: {required_cols}")
        else:
            cat_model = joblib.load("dashboard_data/category_model.joblib")

            st.subheader("1. Categorization Results")
            user_df["predicted_category"] = cat_model.predict(user_df["description"])
            st.bar_chart(user_df["predicted_category"].value_counts())
            st.dataframe(user_df[["description", "amount", "predicted_category"]], use_container_width=True)

            st.subheader("2. Fraud & Anomaly Detection")
            from sklearn.ensemble import IsolationForest
            dup_key = user_df["description"] + "_" + user_df["amount"].astype(str)
            user_df["flag_duplicate"] = dup_key.duplicated(keep=False).astype(int)
            user_df["flag_round_number"] = user_df["amount"].apply(
                lambda x: 1 if x >= 5000 and x % 5000 == 0 else 0)
            if len(user_df) >= 5:
                iso = IsolationForest(n_estimators=100, contamination=0.15, random_state=42)
                user_df["flag_ml_outlier"] = (iso.fit_predict(user_df[["amount"]]) == -1).astype(int)
            else:
                user_df["flag_ml_outlier"] = 0
            user_df["flagged"] = ((user_df["flag_duplicate"] + user_df["flag_round_number"]
                                    + user_df["flag_ml_outlier"]) > 0).astype(int)
            flagged_rows = user_df[user_df["flagged"] == 1]
            st.write(f"{len(flagged_rows)} of {len(user_df)} transactions flagged for review.")
            st.dataframe(flagged_rows[["description", "amount", "flag_duplicate",
                                        "flag_round_number", "flag_ml_outlier"]], use_container_width=True)

            st.subheader("3. Budget vs. Actual (by category)")
            debit_df = user_df[user_df["direction"] == "debit"]
            st.bar_chart(debit_df.groupby("predicted_category")["amount"].sum().sort_values(ascending=False))

            st.subheader("4. Quick Financial Snapshot")
            total_revenue = float(user_df[user_df["direction"] == "credit"]["amount"].sum())
            total_expense = float(user_df[user_df["direction"] == "debit"]["amount"].sum())
            net = total_revenue - total_expense
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Revenue", f"₹{total_revenue:,.0f}")
            col2.metric("Total Expenses", f"₹{total_expense:,.0f}")
            col3.metric("Net Position", f"₹{net:,.0f}")

            # --- Remember this data so other pages (What-If, Assistant, Security Log) can use it ---
            st.session_state["uploaded_df"] = user_df
            st.session_state["uploaded_revenue"] = total_revenue
            st.session_state["uploaded_expense"] = total_expense
            if "session_audit_log" not in st.session_state:
                st.session_state["session_audit_log"] = []
            st.session_state["session_audit_log"].append({
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "user": "dashboard_user", "role": "owner",
                "action": f"upload_data ({uploaded_file.name}, {len(user_df)} rows)",
                "result": "ALLOWED",
            })
            st.success("Data saved -- check What-If Simulator, Ask the Assistant, and Security Log to see it reflected there too.")
elif page == "Transaction Categorization":
    st.header("Transaction & Expense Categorization")
    st.write("TF-IDF + Logistic Regression, validated on both synthetic and real-world text data.")
    col1, col2 = st.columns(2)
    col1.metric("Accuracy (Our Synthetic Data)", f"{m1['accuracy_synthetic']*100:.2f}%")
    col2.metric("Accuracy (Real-World Text Dataset)", f"{m1['accuracy_real']*100:.2f}%")

    st.subheader("Try it yourself")
    user_text = st.text_input("Enter a transaction description:", "UPI-AMAZONWEBSERVICES-8823")
    if user_text:
        cat_model = joblib.load("dashboard_data/category_model.joblib")
        prediction = cat_model.predict([user_text])[0]
        confidence = cat_model.predict_proba([user_text]).max()
        st.success(f"Predicted category: **{prediction}** (confidence: {confidence*100:.1f}%)")

# --- MODULE 2 ---
elif page == "Fraud Detection":
    st.header("Expense Fraud & Anomaly Detection")
    st.write(f"Validated on {m2['total_real_transactions']:,} real credit card transactions "
             f"({m2['total_real_fraud']} confirmed real fraud cases).")
    comp_df = pd.DataFrame({
        "Approach": ["Hybrid Rules + Isolation Forest (Synthetic)",
                     "Isolation Forest (Real, Unsupervised)",
                     "Random Forest (Real, Supervised)"],
        "Precision": [m2['synthetic_precision'], m2['real_iso_precision'], m2['real_rf_precision']],
        "Recall": [m2['synthetic_recall'], m2['real_iso_recall'], m2['real_rf_recall']],
    })
    st.dataframe(comp_df, use_container_width=True)
    st.bar_chart(comp_df.set_index("Approach")[["Precision", "Recall"]])

# --- MODULE 8 ---
elif page == "Financial Health":
    st.header("Financial Health Scoring")
    st.metric("Overall Score", f"{m8['total_score']}/100", m8['rating'])
    st.bar_chart(pd.Series(m8['sub_scores']))

# --- MODULE 9/10 ---
elif page == "Forecasting":
    st.header("Revenue, Expense & Budget Analysis")
    st.subheader("Revenue Forecast (next months)")
    if m9['revenue_forecast']:
        st.line_chart(pd.Series(m9['revenue_forecast']))
    st.subheader("Budget vs. Actual (latest month)")
    st.dataframe(pd.DataFrame(m10), use_container_width=True)

# --- MODULE 11 ---
elif page == "AR/AP Payment Risk":
    st.header("Accounts Receivable Payment-Risk Prediction")
    st.write(f"Trained on {m11['total_real_invoices']:,} real invoices "
             f"(IBM Late Payment Histories, Kaggle) — {m11['late_payment_rate']*100:.1f}% late-payment rate.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Precision", f"{m11['real_precision']:.3f}")
    col2.metric("Recall", f"{m11['real_recall']:.3f}")
    col3.metric("AUC-ROC", f"{m11['real_auc']:.3f}")
    st.subheader("Feature Importance")
    st.bar_chart(pd.Series(m11['feature_importance']))

    st.subheader("Try it yourself")
    credit_terms = st.slider("Credit terms (days)", 15, 90, 30)
    amount = st.number_input("Invoice amount", value=5000)
    hist_late_rate = st.slider("Customer's historical late-payment rate", 0.0, 1.0, 0.2)
    if st.button("Predict payment risk"):
        risk_model_loaded = joblib.load("dashboard_data/ar_risk_model.joblib")
        input_df = pd.DataFrame([[credit_terms, amount, hist_late_rate]],
                                  columns=["credit_terms", "amount", "customer_historical_late_rate"])
        risk_prob = risk_model_loaded.predict_proba(input_df)[0][1]
        st.metric("Predicted probability of late/non-payment", f"{risk_prob*100:.1f}%")

# --- MODULE 12 ---
elif page == "Profitability":
    st.header("Profitability Analysis (Real Superstore Data)")
    st.subheader("Top 10 Most Profitable Customers")
    st.dataframe(pd.DataFrame(m12['top_customers']), use_container_width=True)
    st.subheader("Least Profitable Customers")
    st.dataframe(pd.DataFrame(m12['bottom_customers']), use_container_width=True)
    st.subheader("Profit by Region")
    region_df = pd.DataFrame(m12['region_profit'])
    st.bar_chart(region_df.set_index("Region")["Profit"])

# --- WHAT-IF SIMULATOR (live, interactive) ---
elif page == "What-If Simulator":
    st.header("What-If Scenario Simulator")

    if "uploaded_revenue" in st.session_state:
        st.info(f"Using your uploaded data as the starting point "
                f"(Revenue: ₹{st.session_state['uploaded_revenue']:,.0f}, "
                f"Expenses: ₹{st.session_state['uploaded_expense']:,.0f}).")
        default_revenue = st.session_state["uploaded_revenue"]
        default_expenses = st.session_state["uploaded_expense"]
    else:
        st.caption("Upload data on the 'Upload Your Own Data' page to use your own figures here. Using example figures for now.")
        default_revenue = 8000000
        default_expenses = 6500000

    col1, col2 = st.columns(2)
    current_revenue = col1.number_input("Current Annual Revenue (₹)", value=float(default_revenue))
    current_expenses = col2.number_input("Current Annual Expenses (₹)", value=float(default_expenses))
    new_hires = col1.slider("New Hires", 0, 20, 5)
    salary_per_hire = col2.number_input("Salary per Hire (₹/year)", value=480000)
    price_change = col1.slider("Price Change (%)", -20, 20, 0)
    lost_customer_rev = col2.number_input("Lost Customer Revenue (₹)", value=0)

    projected_revenue = current_revenue * (1 + price_change/100) - lost_customer_rev
    projected_expenses = current_expenses + (new_hires * salary_per_hire)
    current_profit = current_revenue - current_expenses
    projected_profit = projected_revenue - projected_expenses

    st.metric("Projected Profit", f"₹{projected_profit:,.0f}",
              f"{projected_profit - current_profit:+,.0f}")
    if projected_profit > 0:
        st.success("This scenario appears financially sustainable.")
    else:
        st.error("This scenario would result in a net loss.")
# --- NLP ASSISTANT (live) ---
elif page == "Ask the Assistant":
    st.header("Ask the Virtual CFO Assistant")

    if "uploaded_df" in st.session_state:
        st.info("Answering using your uploaded data.")
    else:
        st.caption("Upload data on the 'Upload Your Own Data' page for answers based on your own figures. Using precomputed real-data results for now.")

    question = st.text_input("Ask a question (e.g. 'Which expenses are suspicious?')")
    if question:
        q = question.lower()
        if "suspicious" in q or "fraud" in q:
            if "uploaded_df" in st.session_state:
                flagged_count = int(st.session_state["uploaded_df"]["flagged"].sum())
                total_count = len(st.session_state["uploaded_df"])
                answer = f"Out of {total_count} uploaded transactions, {flagged_count} were flagged as potentially suspicious."
            else:
                answer = (f"Out of {m2['total_real_transactions']:,} real transactions analyzed, "
                          f"the model identifies fraud patterns with {m2['real_rf_precision']*100:.1f}% precision "
                          f"and {m2['real_rf_recall']*100:.1f}% recall using a supervised approach.")
        elif "health" in q:
            if "uploaded_revenue" in st.session_state:
                net = st.session_state["uploaded_revenue"] - st.session_state["uploaded_expense"]
                answer = f"Based on your uploaded data, net position is ₹{net:,.0f}."
            else:
                answer = f"Your financial health score is {m8['total_score']}/100, rated '{m8['rating']}'."
        elif "customer" in q and "loss" in q:
            worst = m12['bottom_customers'][-1]
            answer = f"Your least profitable customer (from real Superstore data) is '{worst.get('Customer Name', 'N/A')}'."
        else:
            answer = "I can answer questions about fraud, financial health, and customer profitability."
        st.write(answer)

# --- SECURITY LOG ---
elif page == "Security Log":
    st.header("Access Control & Audit Log")
    combined_log = m16 + st.session_state.get("session_audit_log", [])
    st.dataframe(pd.DataFrame(combined_log), use_container_width=True)