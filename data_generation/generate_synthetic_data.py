"""
Synthetic SME Financial Data Generator
---------------------------------------
Real SME accounting data is hard to obtain (privacy, licensing), so this
script generates realistic synthetic data for:
  - transactions.csv   (bank transactions w/ description -> category)
  - expenses.csv       (employee/vendor expenses, some seeded anomalies)
  - invoices.csv        (invoices with due dates, payment status)
  - daily_cashflow.csv  (aggregated daily inflow/outflow for forecasting)

Run:  python generate_synthetic_data.py
Output written to ./data/*.csv
"""

import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

N_DAYS = 730  # 2 years of history
START_DATE = datetime(2024, 1, 1)

CATEGORIES = {
    "Office Supplies": ["staples", "paper mart", "office depot", "stationery world"],
    "Software/SaaS": ["aws", "google cloud", "slack", "zoom", "microsoft 365", "notion"],
    "Travel": ["uber", "ola cabs", "indigo airlines", "makemytrip", "irctc"],
    "Utilities": ["electricity board", "water dept", "broadband isp", "mobile recharge"],
    "Rent": ["office rent", "co-working space", "warehouse lease"],
    "Salaries": ["payroll", "salary transfer", "employee reimbursement"],
    "Marketing": ["google ads", "facebook ads", "linkedin ads", "printing press flyers"],
    "Vendor Payment": ["raw material supplier", "packaging vendor", "logistics partner"],
    "Meals & Entertainment": ["restaurant", "cafe", "client dinner", "food delivery"],
    "Insurance": ["health insurance", "office insurance", "vehicle insurance"],
    "Bank Charges": ["bank fee", "processing charge", "overdraft fee"],
    "Revenue/Sales": ["customer payment", "invoice settlement", "pos sale"],
}

VENDORS_LEGIT = [v for vs in CATEGORIES.values() for v in vs]
VENDORS_SUSPICIOUS = ["quickcash traders", "xyz consultancy", "unregistered vendor 47",
                      "cash advance co", "offshore services ltd"]

EMPLOYEES = [f"EMP{str(i).zfill(3)}" for i in range(1, 26)]


def random_date(start, days):
    return start + timedelta(days=random.randint(0, days - 1))


# ---------------------------------------------------------------------------
# 1. TRANSACTIONS (for categorization model)
# ---------------------------------------------------------------------------
def generate_transactions(n=6000):
    rows = []
    for i in range(n):
        cat = random.choice(list(CATEGORIES.keys()))
        merchant = random.choice(CATEGORIES[cat])
        amount = round(np.random.lognormal(mean=6.5, sigma=1.0), 2)
        if cat == "Revenue/Sales":
            amount = abs(amount) * random.uniform(1, 3)
            direction = "credit"
        else:
            direction = "debit"
        desc_templates = [
            f"{merchant.upper()} PAYMENT",
            f"POS {merchant.title()}",
            f"UPI-{merchant.replace(' ', '').upper()}-{random.randint(1000,9999)}",
            f"NEFT TO {merchant.upper()}",
            f"{merchant.title()} Invoice #{random.randint(100,999)}",
        ]
        rows.append({
            "transaction_id": f"TXN{i:06d}",
            "date": random_date(START_DATE, N_DAYS).strftime("%Y-%m-%d"),
            "description": random.choice(desc_templates),
            "amount": amount,
            "direction": direction,
            "category": cat,  # ground truth label for supervised training
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. EXPENSES (with seeded fraud/anomalies for detection model)
# ---------------------------------------------------------------------------
def generate_expenses(n=2500, anomaly_rate=0.04):
    rows = []
    for i in range(n):
        emp = random.choice(EMPLOYEES)
        cat = random.choice(list(CATEGORIES.keys()))
        vendor = random.choice(CATEGORIES[cat])
        amount = round(np.random.normal(loc=3000, scale=1200), 2)
        amount = max(amount, 100)
        is_anomaly = 0
        note = ""

        if random.random() < anomaly_rate:
            is_anomaly = 1
            anomaly_type = random.choice(
                ["duplicate", "suspicious_vendor", "abnormal_amount", "odd_hour", "round_number"]
            )
            if anomaly_type == "duplicate":
                note = "duplicate"  # will be post-processed to create an exact duplicate row
            elif anomaly_type == "suspicious_vendor":
                vendor = random.choice(VENDORS_SUSPICIOUS)
                note = "suspicious_vendor"
            elif anomaly_type == "abnormal_amount":
                amount = amount * random.uniform(8, 20)
                note = "abnormal_amount"
            elif anomaly_type == "odd_hour":
                note = "odd_hour"
            elif anomaly_type == "round_number":
                amount = float(random.choice([10000, 25000, 50000, 100000]))
                note = "round_number"

        rows.append({
            "expense_id": f"EXP{i:06d}",
            "employee_id": emp,
            "date": random_date(START_DATE, N_DAYS).strftime("%Y-%m-%d"),
            "vendor": vendor,
            "category": cat,
            "amount": round(amount, 2),
            "is_anomaly_label": is_anomaly,  # ground truth for evaluation ONLY, not fed to model
            "note": note,
        })

    df = pd.DataFrame(rows)

    # Inject exact duplicates for rows marked 'duplicate'
    dup_rows = df[df["note"] == "duplicate"].copy()
    dup_rows["expense_id"] = dup_rows["expense_id"] + "_DUP"
    df = pd.concat([df, dup_rows], ignore_index=True)
    return df


# ---------------------------------------------------------------------------
# 3. INVOICES (for AR/AP monitoring + payment risk)
# ---------------------------------------------------------------------------
def generate_invoices(n=1200):
    rows = []
    customers = [f"CUST{str(i).zfill(3)}" for i in range(1, 61)]
    for i in range(n):
        issue_date = random_date(START_DATE, N_DAYS - 60)
        credit_terms = random.choice([15, 30, 45, 60])
        due_date = issue_date + timedelta(days=credit_terms)
        amount = round(np.random.lognormal(mean=8.5, sigma=0.8), 2)

        # payment behavior: most pay on time, some late, some unpaid
        behavior = np.random.choice(["on_time", "late", "very_late", "unpaid"], p=[0.65, 0.2, 0.1, 0.05])
        if behavior == "on_time":
            paid_date = due_date - timedelta(days=random.randint(0, 5))
            status = "paid"
        elif behavior == "late":
            paid_date = due_date + timedelta(days=random.randint(1, 20))
            status = "paid"
        elif behavior == "very_late":
            paid_date = due_date + timedelta(days=random.randint(21, 90))
            status = "paid"
        else:
            paid_date = None
            status = "overdue" if due_date < datetime(2025, 12, 31) else "pending"

        rows.append({
            "invoice_id": f"INV{i:06d}",
            "customer_id": random.choice(customers),
            "issue_date": issue_date.strftime("%Y-%m-%d"),
            "due_date": due_date.strftime("%Y-%m-%d"),
            "amount": amount,
            "paid_date": paid_date.strftime("%Y-%m-%d") if paid_date else "",
            "status": status,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. DAILY CASH FLOW (aggregate, for time-series forecasting)
# ---------------------------------------------------------------------------
def generate_daily_cashflow(transactions_df):
    df = transactions_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["signed_amount"] = np.where(df["direction"] == "credit", df["amount"], -df["amount"])
    daily = df.groupby("date")["signed_amount"].sum().reindex(
        pd.date_range(START_DATE, periods=N_DAYS), fill_value=0
    )
    # add weekly seasonality + slight upward trend + noise
    trend = np.linspace(0, 15000, N_DAYS)
    seasonality = 3000 * np.sin(np.arange(N_DAYS) * (2 * np.pi / 7))
    noise = np.random.normal(0, 1500, N_DAYS)
    daily_net = daily.values + trend + seasonality + noise

    out = pd.DataFrame({
        "date": daily.index.strftime("%Y-%m-%d"),
        "net_cashflow": daily_net.round(2),
    })
    out["cumulative_cash_balance"] = out["net_cashflow"].cumsum() + 500000  # opening balance
    return out


if __name__ == "__main__":
    import os
    out_dir = os.path.dirname(os.path.abspath(__file__))

    tx = generate_transactions()
    tx.to_csv(f"{out_dir}/transactions.csv", index=False)

    exp = generate_expenses()
    exp.to_csv(f"{out_dir}/expenses.csv", index=False)

    inv = generate_invoices()
    inv.to_csv(f"{out_dir}/invoices.csv", index=False)

    cash = generate_daily_cashflow(tx)
    cash.to_csv(f"{out_dir}/daily_cashflow.csv", index=False)

    print(f"Generated: {len(tx)} transactions, {len(exp)} expenses, "
          f"{len(inv)} invoices, {len(cash)} days of cashflow.")
