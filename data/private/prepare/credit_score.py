import pandas as pd

DROP = ["ID", "Customer_ID", "Name", "SSN", "Month", "Type_of_Loan"]
CATEGORICAL = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
TARGET = "Credit_Score"


def history_months(value):
    if not isinstance(value, str):
        return float("nan")
    parts = value.split()  # "22 Years and 1 Months"
    return int(parts[0]) * 12 + int(parts[3])


def prepare(df):
    y = df[TARGET].to_numpy()
    df = df.drop(columns=DROP + [TARGET])

    df["Credit_History_Age"] = df["Credit_History_Age"].map(history_months)
    numeric = [c for c in df.columns if c not in CATEGORICAL]
    for col in numeric:
        df[col] = pd.to_numeric(df[col].astype(str).str.strip("_"), errors="coerce")
        df[col] = df[col].clip(df[col].quantile(0.01), df[col].quantile(0.99))
        df[col] = df[col].fillna(df[col].median())

    X = pd.get_dummies(df, columns=CATEGORICAL, dtype=float)
    return X.to_numpy(dtype=float), y
