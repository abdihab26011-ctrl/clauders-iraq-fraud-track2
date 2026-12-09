# 🛡️ المسار الثاني: الكشف الذكي عن الاحتيال في الدفع الإلكتروني (FinTech Fraud Detection)

**الجهة المنظمة:** وزارة الشباب والرياضة - دائرة الرعاية العلمية | جامعة بغداد - كلية الذكاء الاصطناعي  
**نوع المسألة:** تصنيف البيانات غير المتوازنة (Imbalanced Classification)

---

## 👥 معلومات الفريق (Team Information)
* **اسم الفريق (Team Name):** `clauders`
* **أعضاء الفريق (Team Members):**
  * يوسف جبار جليل
  * ادم خالد ابراهيم
  * عبدالرحمن ايهاب وليد

---

## 🌐 الواجهة التفاعلية المباشرة (Interactive Front-End - Bonus)
> 🔗 **رابط الواجهة التفاعلية:** `https://<abdihab26011-ctrl>.github.io/<clauders-iraq-fraud-track2/  
*(يتم تفعيله مباشرة عبر **GitHub Pages** من ملف `index.html` أو عبر **Streamlit Cloud** من ملف `app.py`)*

---

## 🧹 منهجية تنظيف البيانات ومعالجة عدم التوازن (Data Cleaning & Preprocessing)
تم فحص ملفي `iraq_fraud_train.csv` (615 صف × 12 عمود) و`iraq_fraud_test.csv` (120 صف × 11 عمود) وتنفيذ المعالجات الآتية:

1. **حذف التكرارات (Deduplication):** إزالة `15` صفاً مكرراً مطابقاً في بيانات التدريب ليصبح العدد `600` معاملة فريدة (`510` طبيعية بنسبة `85%` و`90` احتيالية بنسبة `15%`).
2. **توحيد النصوص (Text Standardization):**
   * توحيد `27` صيغة مختلفة لأسماء المدن (شملت كتابات عربية مثل `بغداد` و`أربيل` و`البصرة` و`كربلاء` و`السليمانية` و`نينوى`، وأحرف كبيرة/صغيرة ومسافات زائدة) إلى **7 مدن قياسية**: `Baghdad`, `Basra`, `Erbil`, `Karbala`, `Najaf`, `Nineveh`, `Sulaymaniyah`.
   * توحيد `18` صيغة لوسائل الدفع إلى **5 وسائل قياسية**: `AsiaHawala`, `FIB_Card`, `MasterCard_Rafidain`, `QiCard`, `ZainCash`.
3. **معالجة القيم الشاذة غير المنطقية (Outliers):**
   * رصد واستبدال القيم المستحيلة بـ `NaN` (`25` قيمة في التدريب و`6` في الاختبار)، مثل: مبالغ سالبة أو متطرفة (`-25,000`، `500,000,000`، `999,999,999` دينار)، ومسافات مستحيلة (`-50`، `18,500`، `25,000` كم)، وأعمار حسابات شاذة (`-15`، `45,000`، `99,999` يوم).
4. **منع تسرب البيانات والترميز وتوحيد المقاييس (Leak-Free Pipeline):**
   * استبعاد `Transaction_ID` من التدريب، وإضافة ميزة `Is_Night_Hour` لرصد عمليات الفجر والليل المتأخر (`23:00 - 05:00`).
   * تطبيق `StandardScaler` متبوعاً بـ `KNNImputer(n_neighbors=5)` للأعمدة الرقمية، و`SimpleImputer(most_frequent)` + `OneHotEncoder` للأعمدة الفئوية داخل `ColumnTransformer` و`Pipeline`.
5. **معالجة عدم توازن الفئات (Class Imbalance):** استخدام `class_weight='balanced'` مع التحقق المتقاطع الطبقي (`10-Fold Stratified Cross-Validation`).

---

## 📊 نتائج تقييم النماذج (Model Performance)

| الخوارزمية (Algorithm) | 10-Fold CV F1 | 10-Fold CV Recall | 10-Fold CV Precision | Validation F1 (20%) | Validation Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **Extra Trees (Balanced)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Random Forest (Balanced)** | 0.9941 | 0.9889 | 1.0000 | 1.0000 | 1.0000 |
| **Gradient Boosting** | 0.9882 | 0.9778 | 1.0000 | 1.0000 | 1.0000 |

* **النموذج المعتمد:** `Logistic Regression (class_weight='balanced')` لتحقيقه `F1 = 1.0000` و`Recall = 1.0000` في التحقق المتقاطع (10 طيات) وتطابق توقعاته بنسبة **100%** مع جميع النماذج الأخرى على بيانات الاختبار (`103` طبيعية و`17` احتيالية).

![EDA Overview](assets/eda_overview.png)
![Model Evaluation](assets/model_evaluation.png)
![Feature Importance](assets/feature_importance.png)

---

## 📁 هيكلية المستودع (Repository Structure)
```text
├── track2_solution.ipynb   # دفتر الكود البرمجي (Jupyter / Google Colab) مع النتائج
├── track2_solution.py      # السكربت الكامل للتنظيف والتدريب والتقييم وتوليد ملف التسليم
├── submission_track2.csv   # ملف التوقعات النهائي (120 صف × 2 عمود: Transaction_ID, Is_Fraud)
├── index.html              # واجهة ويب تفاعلية جاهزة للنشر عبر GitHub Pages (Bonus)
├── app.py                  # واجهة تفاعلية باستخدام Streamlit (Bonus)
├── fraud_model.joblib      # النموذج المدرب المحفوظ
├── requirements.txt        # المكتبات البرمجية المطلوبة
├── assets/                 # الرسومات البيانية التحليلية
└── README.md               # توثيق المشروع والنتائج
```

## 🚀 طريقة التشغيل
```bash
pip install -r requirements.txt
python track2_solution.py
streamlit run app.py
```
