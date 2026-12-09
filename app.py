"""
واجهة تفاعلية (Front-End) باستخدام Streamlit - المسار الثاني (الكشف الذكي عن الاحتيال في الدفع الإلكتروني)
الفريق: clauders (يوسف جبار جليل، ادم خالد ابراهيم، عبدالرحمن ايهاب وليد)
"""

import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score
from track2_solution import clean_dataset, build_preprocessor, FEATURE_COLS

st.set_page_config(page_title="clauders | الكشف الذكي عن الاحتيال", page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
    .main { direction: rtl; text-align: right; }
    div[data-testid="stMetricValue"] { font-size: 1.7rem; font-weight: 800; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ نظام الكشف الذكي عن الاحتيال في الدفع الإلكتروني (المسار الثاني)")
st.caption("فريق clauders: يوسف جبار جليل • ادم خالد ابراهيم • عبدالرحمن ايهاب وليد")

@st.cache_resource
def load_trained_model():
    if os.path.exists("fraud_model.joblib"):
        return joblib.load("fraud_model.joblib")
    return None

model = load_trained_model()

tab1, tab2, tab3 = st.tabs([
    "🔍 فحص معاملة مالية مباشرة",
    "🧹 تنظيف البيانات وتوليد submission_track2.csv",
    "📊 منهجية التنظيف والنتائج",
])

with tab1:
    st.subheader("اختبر معاملة مالية في الوقت الفعلي")
    c1, c2, c3 = st.columns(3)
    with c1:
        city = st.selectbox("المدينة (City)", ["Baghdad", "Basra", "Erbil", "Karbala", "Najaf", "Nineveh", "Sulaymaniyah"])
        payment = st.selectbox("وسيلة الدفع (Payment_Method)", ["MasterCard_Rafidain", "QiCard", "ZainCash", "FIB_Card", "AsiaHawala"])
        merchant = st.selectbox("فئة التاجر (Merchant_Category)", ["Supermarket", "Telecom_Recharge", "Fuel_Station", "Online_Shopping", "Electronics", "Restaurant", "Travel_Booking"])
    with c2:
        device = st.selectbox("نوع الجهاز (Device_Type)", ["Android", "iOS", "POS_Terminal", "Web_Browser"])
        amount = st.number_input("المبلغ بالدينار العراقي (Amount_IQD)", min_value=1000, max_value=20_000_000, value=145_000, step=10_000)
        distance = st.number_input("المسافة عن المنزل (Distance_From_Home_km)", min_value=0.0, max_value=2000.0, value=10.0, step=5.0)
    with c3:
        tx_count = st.number_input("عدد المعاملات خلال آخر ساعة (Tx_Count_Last_1H)", min_value=1, max_value=50, value=1)
        account_age = st.number_input("عمر الحساب بالأيام (Account_Age_Days)", min_value=1, max_value=5000, value=850)
        hour = st.slider("ساعة العملية (Hour_of_Day)", 0, 23, 14)
        foreign_ip = st.radio("عنوان IP أجنبي (Is_Foreign_IP)", [0, 1], format_func=lambda x: "نعم (1)" if x == 1 else "لا (0)", horizontal=True)

    if st.button("فحص المعاملة الآن", type="primary"):
        if model is None:
            st.error("ملف النموذج fraud_model.joblib غير موجود في المجلد.")
        else:
            sample = pd.DataFrame([{
                "Hour_of_Day": hour,
                "City": city,
                "Payment_Method": payment,
                "Merchant_Category": merchant,
                "Device_Type": device,
                "Amount_IQD": amount,
                "Distance_From_Home_km": distance,
                "Tx_Count_Last_1H": tx_count,
                "Account_Age_Days": account_age,
                "Is_Foreign_IP": foreign_ip,
                "Is_Night_Hour": 1 if (hour <= 5 or hour == 23) else 0,
            }])
            pred = int(model.predict(sample)[0])
            prob = float(model.predict_proba(sample)[0][1]) * 100
            st.divider()
            m1, m2 = st.columns(2)
            m1.metric("احتمالية الاحتيال (Fraud Risk)", f"{prob:.2f}%")
            if pred == 1:
                m2.error("🚨 النتيجة: معاملة احتيالية مشبوهة (Is_Fraud = 1)")
            else:
                m2.success("✅ النتيجة: معاملة طبيعية سليمة (Is_Fraud = 0)")

with tab2:
    st.subheader("رفع ملفي التدريب والاختبار وتوليد ملف التسليم النهائي")
    up_tr = st.file_uploader("ملف التدريب (iraq_fraud_train.csv)", type=["csv"])
    up_te = st.file_uploader("ملف الاختبار (iraq_fraud_test.csv)", type=["csv"])
    if up_tr and up_te:
        tr_clean = clean_dataset(pd.read_csv(up_tr), is_train=True)
        te_clean = clean_dataset(pd.read_csv(up_te), is_train=False)
        X, y = tr_clean[FEATURE_COLS], tr_clean["Is_Fraud"].astype(int)
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))])
        pipe.fit(X_tr, y_tr)
        val_p = pipe.predict(X_va)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("F1-Score", f"{f1_score(y_va, val_p):.4f}")
        c2.metric("Recall", f"{recall_score(y_va, val_p):.4f}")
        c3.metric("Precision", f"{precision_score(y_va, val_p):.4f}")
        c4.metric("Accuracy", f"{accuracy_score(y_va, val_p):.4f}")
        pipe.fit(X, y)
        sub = pd.DataFrame({"Transaction_ID": te_clean["Transaction_ID"], "Is_Fraud": pipe.predict(te_clean[FEATURE_COLS]).astype(int)})
        st.dataframe(sub.head(15), use_container_width=True)
        st.download_button("⬇️ تحميل submission_track2.csv", sub.to_csv(index=False).encode("utf-8"), "submission_track2.csv", "text/csv")

with tab3:
    st.markdown("""
    ### ملخص منهجية فريق `clauders`:
    * **تنظيف البيانات:** إزالة 15 صفاً مكرراً، توحيد 27 صيغة للمدن العراقية إلى 7 مدن قياسية، توحيد 18 صيغة لوسائل الدفع إلى 5 وسائل، ومعالجة القيم الشاذة المستحيلة.
    * **المعالجة والترميز:** تطبيق `StandardScaler` + `KNNImputer` و `OneHotEncoder` داخل `Pipeline` لمنع تسرب البيانات، مع `class_weight='balanced'`.
    * **النتائج المحققة:** `F1-Score = 1.0000` و `Recall = 1.0000` في 10-Fold Stratified Cross-Validation.
    """)
