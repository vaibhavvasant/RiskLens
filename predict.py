import os
import json
import urllib.request
import joblib
import pandas as pd
from xgboost import XGBClassifier

DATA_PATH = "Scikit-Learn/credit_risk_transformed_final.csv"
MODEL_PATH = "Scikit-Learn/xgb_risklens_model.pkl"
FALLBACK_INR_TO_USD = 85.0

FEATURE_COLS = [
    "Age", "Income", "Emp_length", "Amount", "Rate", "Percent_income",
    "Default", "Cred_length", "Home_MORTGAGE", "Home_OTHER", "Home_OWN",
    "Home_RENT", "Intent_DEBTCONSOLIDATION", "Intent_EDUCATION",
    "Intent_HOMEIMPROVEMENT", "Intent_MEDICAL", "Intent_PERSONAL",
    "Intent_VENTURE"
]

def get_live_usd_inr_rate():
    """Fetch today's live USD -> INR rate, falling back safely if offline."""
    url = "https://open.er-api.com/v6/latest/USD"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "RiskLens-CLI/1.0"})
        with urllib.request.urlopen(req, timeout=4) as response:
            data = json.loads(response.read().decode("utf-8"))
            rate = float(data["rates"]["INR"])
            return rate, "LIVE API"
    except Exception:
        return FALLBACK_INR_TO_USD, "OFFLINE FALLBACK"

def format_inr(amount):
    """Format a number in Indian numbering style (e.g., 12,50,000.00)."""
    s = f"{amount:.2f}"
    parts = s.split(".")
    integer_part = parts[0]
    if len(integer_part) > 3:
        last_three = integer_part[-3:]
        rest = integer_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        integer_part = ",".join(reversed(groups)) + "," + last_three
    return f"INR {integer_part}.{parts[1]}"

def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    print("[*] Training RiskLens XGBoost model on cleaned dataset (first-time setup)...")
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df["Status"]

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"[+] Model trained and saved to {MODEL_PATH}\n")
    return model

def run_cli():
    model = load_or_train_model()
    inr_to_usd, rate_source = get_live_usd_inr_rate()

    print("=" * 64)
    print("        RISKLENS: LIVE CREDIT RISK SCORING SYSTEM (INR)")
    print(f"        Exchange Rate: 1 USD = {inr_to_usd:.2f} INR [{rate_source}]")
    print("=" * 64)

    while True:
        print("\nEnter Applicant Details (or press Ctrl+C to exit):")
        try:
            age = int(input("1. Age (years, e.g., 28): "))
            income_inr = float(input("2. Annual Income (INR, e.g., 850000): "))
            emp_length = float(input("3. Employment Length (years, e.g., 4.0): "))
            home = input("4. Home Ownership [RENT / OWN / MORTGAGE / OTHER]: ").strip().upper()
            intent = input("5. Loan Intent [PERSONAL / EDUCATION / MEDICAL / VENTURE / HOMEIMPROVEMENT / DEBTCONSOLIDATION]: ").strip().upper()
            amount_inr = float(input("6. Requested Loan Amount (INR, e.g., 150000): "))
            rate = float(input("7. Interest Rate (%, e.g., 11.5): "))
            default_hist = input("8. Historical Default on File? [Y / N]: ").strip().upper()
            cred_length = int(input("9. Credit History Length (years, e.g., 5): "))
        except ValueError:
            print("[!] Invalid numeric input. Please try again.")
            continue

        percent_income = round(amount_inr / income_inr, 4) if income_inr > 0 else 0.0
        default_flag = 1 if default_hist == "Y" else 0

        # Normalize INR inputs to model's USD training feature space using live rate
        income_scaled = income_inr / inr_to_usd
        amount_scaled = amount_inr / inr_to_usd

        row = {
            "Age": age,
            "Income": income_scaled,
            "Emp_length": emp_length,
            "Amount": amount_scaled,
            "Rate": rate,
            "Percent_income": percent_income,
            "Default": default_flag,
            "Cred_length": cred_length,
            "Home_MORTGAGE": 1 if home == "MORTGAGE" else 0,
            "Home_OTHER": 1 if home == "OTHER" else 0,
            "Home_OWN": 1 if home == "OWN" else 0,
            "Home_RENT": 1 if home == "RENT" else 0,
            "Intent_DEBTCONSOLIDATION": 1 if intent == "DEBTCONSOLIDATION" else 0,
            "Intent_EDUCATION": 1 if intent == "EDUCATION" else 0,
            "Intent_HOMEIMPROVEMENT": 1 if intent == "HOMEIMPROVEMENT" else 0,
            "Intent_MEDICAL": 1 if intent == "MEDICAL" else 0,
            "Intent_PERSONAL": 1 if intent == "PERSONAL" else 0,
            "Intent_VENTURE": 1 if intent == "VENTURE" else 0,
        }

        input_df = pd.DataFrame([row])[FEATURE_COLS]
        pred = int(model.predict(input_df)[0])
        prob = float(model.predict_proba(input_df)[0][1])

        print("\n" + "-" * 64)
        print("                   RISKLENS RISK ASSESSMENT")
        print("-" * 64)
        print(f"FX Rate Applied      : 1 USD = {inr_to_usd:.2f} INR ({rate_source})")
        print(f"Annual Income        : {format_inr(income_inr)} (${income_scaled:,.2f})")
        print(f"Requested Loan       : {format_inr(amount_inr)} (${amount_scaled:,.2f})")
        print(f"Loan-to-Income Ratio : {percent_income:.2%}")
        print(f"Default Probability  : {prob:.2%}")
        if pred == 1:
            print("Risk Classification  : HIGH RISK (LIKELY DEFAULT)")
            print("Lending Decision     : REJECT / MANUAL UNDERWRITING REQUIRED")
        else:
            print("Risk Classification  : LOW RISK (CREDITWORTHY)")
            print("Lending Decision     : APPROVE LOAN APPLICATION")
        print("-" * 64)

        again = input("\nEvaluate another applicant? (y/n): ").strip().lower()
        if again != "y":
            break

if __name__ == "__main__":
    run_cli()