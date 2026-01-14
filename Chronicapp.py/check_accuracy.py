# check_accuracy.py
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
import sys

def find_col(df, candidates):
    """Return first candidate column name that exists in df, else None."""
    for c in candidates:
        if c in df.columns:
            return c
    return None

def ensure_col(df, name, candidates, default):
    """Ensure df has column `name`. If one of candidates exists, copy it to name.
    Otherwise create name filled with default and warn."""
    col = find_col(df, candidates)
    if col:
        if col != name:
            df[name] = df[col]
        return True, col
    else:
        df[name] = default
        print(f"WARNING: Column for '{name}' not found among {candidates}. Creating default column with value {default}.")
        return False, None

def to_int_series(s):
    try:
        return s.astype(int)
    except:
        return s.fillna(0).astype(int)

def main():
    # filenames (must be in same folder)
    diabetes_csv = "diabetes_prediction_dataset.csv"
    cardio_csv = "cardio_train.csv"

    # models / scalers
    rf_diab_file = "rf_diabetes_model.pkl"
    scaler_diab_file = "scaler_diabetes.pkl"
    rf_cardio_file = "rf_cardio_model.pkl"
    scaler_cardio_file = "scaler_cardio.pkl"

    # load CSVs
    try:
        df_d = pd.read_csv(diabetes_csv)
        print(f"Loaded diabetes CSV with columns: {list(df_d.columns)}")
    except Exception as e:
        print(f"ERROR: Could not load {diabetes_csv}: {e}")
        sys.exit(1)

    try:
        df_c = pd.read_csv(cardio_csv)
        print(f"Loaded cardio CSV with columns: {list(df_c.columns)}")
    except Exception as e:
        print(f"ERROR: Could not load {cardio_csv}: {e}")
        sys.exit(1)

    # ---- Prepare diabetes dataframe to match model features ----
    # Model expects: ['pregnancies','glucose','bloodpressure','skinthickness','insulin','bmi','dpf','age']
    # Try to map common alternative names
    ensure_col(df_d, 'pregnancies', ['pregnancies','pregnancy_count','pregnancy'], 0)
    ensure_col(df_d, 'glucose', ['glucose','blood_glucose_level','BloodGlucose','glucose_mg/dL','glucose_level'], df_d.get('glucose', pd.Series(100)).median() if 'glucose' in df_d else 100)
    # bloodpressure: accept single BP or systolic/diastolic - prefer single if exists
    bp_found, bp_src = ensure_col(df_d, 'bloodpressure', ['bloodpressure','blood_pressure','bp','bp_sys','systolic','systolic_bp','blood_pressure_systolic'], None)
    if not bp_found:
        # try to build from systolic if present in df_d
        alt = find_col(df_d, ['bp_sys','systolic','ap_hi','SystolicBP','bp_systolic'])
        alt2 = find_col(df_d, ['bp_dia','diastolic','ap_lo','DiastolicBP','bp_diastolic'])
        if alt:
            df_d['bloodpressure'] = df_d[alt]
            print(f"INFO: Using column '{alt}' for bloodpressure in diabetes data.")
        elif alt2:
            df_d['bloodpressure'] = df_d[alt2]
            print(f"INFO: Using column '{alt2}' for bloodpressure in diabetes data.")
        else:
            df_d['bloodpressure'] = 80
            print("WARNING: No bp column found; setting bloodpressure=80 as default.")

    ensure_col(df_d, 'skinthickness', ['skinthickness','skin_thickness','skin_fold','SkinThickness'], 25)
    ensure_col(df_d, 'insulin', ['insulin','Insulin','insulin_uIU','insulin_level','HbA1c_level'], 100)
    ensure_col(df_d, 'bmi', ['bmi','BMI','body_mass_index'], df_d.get('bmi', pd.Series(25)).median() if 'bmi' in df_d else 25)
    ensure_col(df_d, 'dpf', ['dpf','diabetes_pedigree_function','pedigree','diabetes_pedigree'], 0.5)
    ensure_col(df_d, 'age', ['age','Age','years_old'], df_d.get('age', pd.Series(30)).median() if 'age' in df_d else 30)

    # check target for diabetes
    y_col_d = find_col(df_d, ['diabetes','Diabetes','diabetic','label'])
    if not y_col_d:
        print("ERROR: Could not find target column for diabetes (expected 'diabetes' or similar).")
        sys.exit(1)
    y_d = df_d[y_col_d].astype(int)

    # Prepare X_d in exact order
    try:
        X_d = df_d[['pregnancies','glucose','bloodpressure','skinthickness','insulin','bmi','dpf','age']].astype(float)
    except Exception as e:
        print("ERROR while building diabetes feature matrix:", e)
        print("Current df columns:", list(df_d.columns))
        sys.exit(1)

    # ---- Prepare cardio dataframe to match model features ----
    # Model expects: ['age','height','weight','ap_hi','ap_lo','cholesterol','gluc','smoke','alco','active']
    ensure_col(df_c, 'age', ['age','Age','years_old'], 30)
    ensure_col(df_c, 'height', ['height','Height','stature','height_cm'], 165)
    ensure_col(df_c, 'weight', ['weight','Weight','mass','weight_kg'], 70)
    # systolic/diastolic mapping
    bp_hi = find_col(df_c, ['ap_hi','ap_hi (mmHg)','systolic','bp_sys','SystolicBP','ap_hi_mmHg'])
    bp_lo = find_col(df_c, ['ap_lo','ap_lo (mmHg)','diastolic','bp_dia','DiastolicBP','ap_lo_mmHg'])
    if bp_hi:
        df_c['ap_hi'] = df_c[bp_hi]
    else:
        # try common alternatives in diabetes file
        alt = find_col(df_c, ['bp_sys','systolic','SystolicBP'])
        if alt:
            df_c['ap_hi'] = df_c[alt]
        else:
            df_c['ap_hi'] = 120
            print("WARNING: ap_hi not found in cardio data; default 120 used.")
    if bp_lo:
        df_c['ap_lo'] = df_c[bp_lo]
    else:
        alt2 = find_col(df_c, ['bp_dia','diastolic','DiastolicBP'])
        if alt2:
            df_c['ap_lo'] = df_c[alt2]
        else:
            df_c['ap_lo'] = 80
            print("WARNING: ap_lo not found in cardio data; default 80 used.")

    # cholesterol
    ensure_col(df_c, 'cholesterol', ['cholesterol','chol','chol_level'], 1)

    # gluc: cardio often expects category 1/2/3; try to map from glucose numeric if present
    gluc_col = find_col(df_c, ['gluc','glucose','blood_glucose_level','glucose_mg/dL'])
    if gluc_col:
        # convert numeric glucose to category if needed
        try:
            g = df_c[gluc_col].astype(float)
            def gcat(v):
                if v <= 99: return 1
                if v <= 125: return 2
                return 3
            df_c['gluc'] = g.apply(gcat)
            print(f"INFO: Mapped numeric '{gluc_col}' to categorical 'gluc' for cardio model.")
        except:
            df_c['gluc'] = pd.to_numeric(df_c[gluc_col], errors='coerce').fillna(1).astype(int)
    else:
        df_c['gluc'] = 1
        print("WARNING: no glucose/gluc column found for cardio; defaulting 'gluc' to 1.")

    # smoke/alco/active mapping
    # smoking candidates
    s_col = find_col(df_c, ['smoke','smoking','smoking_history','smoker','smokes'])
    if s_col:
        df_c['smoke'] = df_c[s_col].apply(lambda v: 1 if str(v).strip().lower() in ['1','yes','y','true','smoker','smokes'] else 0)
    else:
        df_c['smoke'] = 0
        print("INFO: 'smoke' not found; default 0 used.")

    a_col = find_col(df_c, ['alco','alcohol','alcohol_use','drinks'])
    if a_col:
        df_c['alco'] = df_c[a_col].apply(lambda v: 1 if str(v).strip().lower() in ['1','yes','y','true'] else 0)
    else:
        df_c['alco'] = 0
        print("INFO: 'alco' not found; default 0 used.")

    act_col = find_col(df_c, ['active','physically_active','activity','is_active'])
    if act_col:
        df_c['active'] = df_c[act_col].apply(lambda v: 1 if str(v).strip().lower() in ['1','yes','y','true'] else 0)
    else:
        df_c['active'] = 1
        print("INFO: 'active' not found; default 1 used.")

    # check cardio target
    y_col_c = find_col(df_c, ['cardio','cardiovascular','has_cardio','target','cardio_target'])
    if not y_col_c:
        print("ERROR: Could not find target column for cardio (expected 'cardio' or similar).")
        sys.exit(1)
    y_c = df_c[y_col_c].astype(int)

    # build X_c in order
    try:
        X_c = df_c[['age','height','weight','ap_hi','ap_lo','cholesterol','gluc','smoke','alco','active']].astype(float)
    except Exception as e:
        print("ERROR while building cardio feature matrix:", e)
        print("Columns present:", list(df_c.columns))
        sys.exit(1)

    # ---- Load models and scalers ----
    try:
        rf_diab = joblib.load(rf_diab_file)
        scaler_diab = joblib.load(scaler_diab_file)
        rf_cardio = joblib.load(rf_cardio_file)
        scaler_cardio = joblib.load(scaler_cardio_file)
    except Exception as e:
        print("ERROR loading models/scalers:", e)
        sys.exit(1)

    # transform and predict
    try:
        Xd_scaled = scaler_diab.transform(X_d)
        pred_d = rf_diab.predict(Xd_scaled)
        acc_d = accuracy_score(y_d, pred_d)
        print("\n--- DIABETES MODEL ACCURACY ---")
        print(f"Diabetes accuracy: {acc_d:.4f} ({acc_d*100:.2f}%)")
    except Exception as e:
        print("ERROR during diabetes prediction/accuracy:", e)

    try:
        Xc_scaled = scaler_cardio.transform(X_c)
        pred_c = rf_cardio.predict(Xc_scaled)
        acc_c = accuracy_score(y_c, pred_c)
        print("\n--- CARDIO MODEL ACCURACY ---")
        print(f"Cardio accuracy: {acc_c:.4f} ({acc_c*100:.2f}%)")
    except Exception as e:
        print("ERROR during cardio prediction/accuracy:", e)

if __name__ == "__main__":
    main()
