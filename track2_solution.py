"""
هاكاثون البيانات والذكاء الاصطناعي - المسار الثاني: الكشف الذكي عن الاحتيال في الدفع الإلكتروني
وزارة الشباب والرياضة - دائرة الرعاية العلمية | جامعة بغداد - كلية الذكاء الاصطناعي

الفريق: clauders
أعضاء الفريق:
- يوسف جبار جليل
- ادم خالد ابراهيم
- عبدالرحمن ايهاب وليد
"""

import re
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score

CITY_MAP = {
    "baghdad": "Baghdad", "بغداد": "Baghdad",
    "erbil": "Erbil", "أربيل": "Erbil", "اربيل": "Erbil",
    "basra": "Basra", "البصرة": "Basra",
    "nineveh": "Nineveh", "نينوى": "Nineveh",
    "sulaymaniyah": "Sulaymaniyah", "السليمانية": "Sulaymaniyah",
    "najaf": "Najaf", "النجف": "Najaf",
    "karbala": "Karbala", "كربلاء": "Karbala",
}

PAYMENT_MAP = {
    "mastercardrafidain": "MasterCard_Rafidain",
    "qicard": "QiCard",
    "zaincash": "ZainCash",
    "fibcard": "FIB_Card",
    "asiahawala": "AsiaHawala",
}

FEATURE_COLS = [
    "Hour_of_Day", "City", "Payment_Method", "Merchant_Category", "Device_Type",
    "Amount_IQD", "Distance_From_Home_km", "Tx_Count_Last_1H", "Account_Age_Days",
    "Is_Foreign_IP", "Is_Night_Hour",
]
NUM_COLS = [
    "Hour_of_Day", "Amount_IQD", "Distance_From_Home_km",
    "Tx_Count_Last_1H", "Account_Age_Days", "Is_Foreign_IP", "Is_Night_Hour",
]
CAT_COLS = ["City", "Payment_Method", "Merchant_Category", "Device_Type"]


def clean_city(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    key = re.sub(r"[^a-zA-Z\u0600-\u06FF]", "", s.lower())
    return CITY_MAP.get(key, s)


def clean_payment(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    key = re.sub(r"[^a-zA-Z0-9]", "", s.lower())
    return PAYMENT_MAP.get(key, s)


def clean_dataset(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """تنظيف البيانات: إزالة التكرار، توحيد النصوص، ومعالجة القيم الشاذة بدون تسرب بيانات."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    if is_train:
        df = df.drop_duplicates()
        df = df.drop_duplicates(subset=["Transaction_ID"], keep="first")

    df["City"] = df["City"].apply(clean_city)
    df["Payment_Method"] = df["Payment_Method"].apply(clean_payment)
    df["Merchant_Category"] = df["Merchant_Category"].astype(str).str.strip()
    df["Device_Type"] = df["Device_Type"].apply(lambda x: np.nan if pd.isna(x) else str(x).strip())

    # تحويل القيم الشاذة غير المنطقية إلى NaN ليتم تعويضها لاحقاً داخل Pipeline
    df.loc[(df["Amount_IQD"] <= 0) | (df["Amount_IQD"] > 10_000_000), "Amount_IQD"] = np.nan
    df.loc[(df["Distance_From_Home_km"] < 0) | (df["Distance_From_Home_km"] > 2_000), "Distance_From_Home_km"] = np.nan
    df.loc[(df["Account_Age_Days"] < 0) | (df["Account_Age_Days"] > 5_000), "Account_Age_Days"] = np.nan
    df.loc[(df["Hour_of_Day"] < 0) | (df["Hour_of_Day"] > 23), "Hour_of_Day"] = np.nan
    df.loc[df["Tx_Count_Last_1H"] < 0, "Tx_Count_Last_1H"] = np.nan

    # ميزة هندسية لرصد معاملات الفجر والليل المتأخر (23:00 - 05:00)
    df["Is_Night_Hour"] = df["Hour_of_Day"].apply(
        lambda h: 1 if (pd.notna(h) and (h <= 5 or h == 23)) else 0
    )
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler()), ("imputer", KNNImputer(n_neighbors=5))]), NUM_COLS),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
        ]
    )


def main():
    train_raw = pd.read_csv("iraq_fraud_train.csv")
    test_raw = pd.read_csv("iraq_fraud_test.csv")

    train_clean = clean_dataset(train_raw, is_train=True)
    test_clean = clean_dataset(test_raw, is_train=False)

    X = train_clean[FEATURE_COLS]
    y = train_clean["Is_Fraud"].astype(int)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    models = {
        "Logistic Regression (Balanced)": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "Extra Trees (Balanced)": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=42),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=300, max_depth=12, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
    }

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    print("=== نتائج تقييم النماذج (10-Fold Stratified CV & 20% Validation) ===")
    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
        scores = cross_validate(pipe, X, y, cv=cv, scoring=["f1", "recall", "precision", "accuracy"])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        print(
            f"{name:32s} | CV F1: {scores['test_f1'].mean():.4f} | CV Recall: {scores['test_recall'].mean():.4f} "
            f"| Val F1: {f1_score(y_val, preds):.4f} | Val Acc: {accuracy_score(y_val, preds):.4f}"
        )

    final_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    final_pipeline.fit(X, y)
    joblib.dump(final_pipeline, "fraud_model.joblib")

    test_preds = final_pipeline.predict(test_clean[FEATURE_COLS]).astype(int)
    submission = pd.DataFrame({
        "Transaction_ID": test_clean["Transaction_ID"].values,
        "Is_Fraud": test_preds,
    })
    submission.to_csv("submission_track2.csv", index=False)
    print(f"\nSaved submission_track2.csv ({len(submission)} rows) | Fraud={int(test_preds.sum())}, Normal={int((test_preds==0).sum())}")


if __name__ == "__main__":
    main()
