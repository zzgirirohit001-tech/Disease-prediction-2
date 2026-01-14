# inspect_models.py
import joblib
from pathlib import Path
p = Path('.')

files = [
    ("diabetes model", p/"rf_diabetes_model.pkl"),
    ("diabetes scaler", p/"scaler_diabetes.pkl"),
    ("cardio model", p/"rf_cardio_model.pkl"),
    ("cardio scaler", p/"scaler_cardio.pkl"),
]

for name, f in files:
    print("----", name, "(", f.name, ") ----")
    if not f.exists():
        print(" MISSING FILE:", f)
        print()
        continue
    try:
        obj = joblib.load(f)
    except Exception as e:
        print(" FAILED to load:", e)
        print()
        continue
    # print helpful attributes
    attrs = []
    if hasattr(obj, "n_features_in_"):
        attrs.append(("n_features_in_", getattr(obj, "n_features_in_")))
    if hasattr(obj, "feature_names_in_"):
        attrs.append(("feature_names_in_", list(getattr(obj, "feature_names_in_"))))
    if hasattr(obj, "n_features_"):
        attrs.append(("n_features_", getattr(obj, "n_features_")))
    if hasattr(obj, "estimators_"):
        attrs.append(("n_estimators", len(getattr(obj, "estimators_"))))
    if hasattr(obj, "classes_"):
        attrs.append(("classes_", list(getattr(obj, "classes_"))))
    if attrs:
        for k,v in attrs:
            print(" ", k, ":", v)
    else:
        print(" No standard sklearn attributes found; object type:", type(obj))
    print()
