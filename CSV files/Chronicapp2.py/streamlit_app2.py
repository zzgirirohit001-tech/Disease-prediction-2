"""
Streamlit UI — updated to match your previous UI and the 11-feature app schema

Features added/changed in this version:
- Keeps dynamic CSV-matching behavior from the prior file
- Adds a preset mode specifically for your 11-feature app (Age, Sex, BMI, Glucose, SystolicBP, DiastolicBP, Smoking, ChestPain, Wheezing, Cough, Fatigue)
- If you choose the "11-feature app" mode it will render inputs exactly in that order and provide an option to save the feature vector as CSV
- Auto-detects common delimiters when reading CSVs and shows a sample preview
- Optional: load a `trained.pk1` (pickle) containing a dict with keys `{'model','scaler','features'}` and run a one-row prediction
- Helpful warnings when model-expected features do not match current UI fields

Save as: streamlit_dynamic_ui.py
Run: streamlit run streamlit_dynamic_ui.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import pickle

st.set_page_config(page_title="Updated UI — Match CSV or 11-feature app", layout="wide")
st.title("Updated UI — Match your CSV or the 11-feature app")

st.markdown(
    """
This UI preserves CSV header order and encodings, and also provides a preset interface that exactly matches the 11 features from your app screenshot.

**Modes**
- Dynamic CSV mode: Upload any CSV and the UI renders inputs in its column order.
- 11-feature app mode: UI renders inputs in this exact order:
  `Age,Sex,BMI,Glucose,SystolicBP,DiastolicBP,Smoking,ChestPain,Wheezing,Cough,Fatigue`

You can preview feature vectors and (optionally) upload a trained model `trained.pk1` containing a pickled dict `{'model':..., 'scaler':..., 'features':[...]} `. The app will attempt to prepare the feature vector in the model's expected order.
"""
)

# ----------------- helpers -----------------------------------------------------

def detect_sep(sample: str) -> str:
    for sep in [',',';','	','|']:
        try:
            df = pd.read_csv(io.StringIO(sample), sep=sep, nrows=3)
            if df.shape[1] > 1:
                return sep
        except Exception:
            continue
    return ','


def read_csv_flexible(f):
    if hasattr(f, 'read'):
        raw = f.read()
        if isinstance(raw, bytes):
            try:
                raw = raw.decode('utf-8')
            except Exception:
                raw = raw.decode('latin1', errors='ignore')
    else:
        with open(f, 'rb') as fh:
            raw = fh.read().decode('utf-8', errors='ignore')
    sep = detect_sep(raw[:2000])
    try:
        df = pd.read_csv(io.StringIO(raw), sep=sep, engine='python')
    except Exception:
        df = pd.read_csv(io.StringIO(raw), sep=',', engine='python')
    return df


def infer_type(series: pd.Series):
    if pd.api.types.is_numeric_dtype(series):
        return 'numeric'
    if series.nunique(dropna=True) <= 10:
        return 'categorical'
    return 'text'


def encode_value_for_model(colname: str, rawval):
    s = str(colname).lower()
    if isinstance(rawval, str):
        rv = rawval.strip()
        if rv.lower() in ('yes','no'):
            return 1.0 if rv.lower()=='yes' else 0.0
        if rv.lower() in ('male','female','m','f'):
            return 1.0 if rv.lower().startswith('m') else 0.0
        try:
            return float(rv)
        except:
            return 0.0
    if isinstance(rawval, (int, float, np.integer, np.floating)):
        return float(rawval)
    if isinstance(rawval, (bool, np.bool_)):
        return 1.0 if rawval else 0.0
    try:
        return float(rawval)
    except:
        return 0.0

# ----------------- UI: mode selection -----------------------------------------
mode = st.radio('Choose UI mode:', ['Dynamic CSV (auto)', '11-feature app (preset)'])

# file upload
col1, col2 = st.columns([1,1])
with col1:
    uploaded_file = st.file_uploader('Upload CSV (optional) — UI will infer schema', type=['csv'])
    use_example = st.checkbox('Use server-side cardio_train.csv as example')
with col2:
    uploaded_model = st.file_uploader('Upload trained model (optional, .pkl/.pk1)', type=['pkl','pk1','bin'])

# load df if provided
df = None
if uploaded_file is None and not use_example and mode.startswith('Dynamic'):
    st.info('Upload a CSV or check "Use server-side cardio_train.csv" to use dynamic CSV mode.')

if mode.startswith('Dynamic'):
    if use_example:
        try:
            df = read_csv_flexible('/mnt/data/cardio_train.csv')
        except Exception as e:
            st.error('Failed to load example cardio_train.csv: ' + str(e))
    elif uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            df = read_csv_flexible(uploaded_file)
        except Exception as e:
            st.error('Failed to read uploaded CSV: ' + str(e))

# ----------------- Build inputs ------------------------------------------------

# helper to render inputs given a list of fields and optional sample df

def render_inputs_for_columns(columns, sample_df=None):
    inputs = {}
    for col in columns:
        series = None
        if sample_df is not None and col in sample_df.columns:
            series = sample_df[col].dropna()
        else:
            series = pd.Series(dtype='float')
        typ = infer_type(series) if len(series)>0 else 'numeric'
        lname = col.lower()

        # heuristics
        if 'age' in lname:
            if len(series)>0 and series.dtype != 'O' and series.median()>365:
                default = int(series.median() / 365)
            else:
                default = int(series.median() if len(series)>0 else 30)
            inputs[col] = st.number_input(col, value=default, format='%d')
        elif 'sex' in lname or 'gender' in lname:
            inputs[col] = st.selectbox(col, ['Male','Female'])
        elif 'bmi' in lname:
            default = float(series.median() if len(series)>0 else 25.0)
            inputs[col] = st.number_input(col, value=round(default,2), format='%.2f')
        elif 'gluc' in lname or 'glucose' in lname or 'blood_glucose' in lname:
            default = float(series.median() if len(series)>0 else 100.0)
            inputs[col] = st.number_input(col, value=round(default,2), format='%.2f')
        elif 'syst' in lname or 'ap_hi' in lname or 'sbp' in lname:
            default = int(series.median() if len(series)>0 else 120)
            inputs[col] = st.number_input(col, value=default, format='%d')
        elif 'dia' in lname or 'ap_lo' in lname or 'dbp' in lname:
            default = int(series.median() if len(series)>0 else 80)
            inputs[col] = st.number_input(col, value=default, format='%d')
        elif 'smok' in lname or 'smoke' in lname:
            inputs[col] = st.selectbox(col, ['No','Yes'])
        else:
            if typ == 'numeric':
                default = float(series.median() if len(series)>0 else 0.0)
                inputs[col] = st.number_input(col, value=round(default,2), format='%.2f')
            elif typ == 'categorical':
                opts = sorted([str(x) for x in series.unique() if pd.notna(x)])
                if len(opts)==0:
                    opts = ['No','Yes']
                inputs[col] = st.selectbox(col, opts)
            else:
                default = str(series.iloc[0]) if len(series)>0 else ''
                inputs[col] = st.text_input(col, value=default)
    return inputs

# render according to mode
if mode.startswith('Dynamic'):
    if df is None:
        st.stop()
    st.subheader('Detected columns (in header order)')
    st.write(list(df.columns))
    st.subheader('Input editor — values you will send (order = CSV header)')
    inputs = render_inputs_for_columns(list(df.columns), sample_df=df)
else:
    # 11-feature preset
    st.subheader('11-feature app preset — inputs will be rendered in this exact order')
    preset = ['Age','Sex','BMI','Glucose','SystolicBP','DiastolicBP','Smoking','ChestPain','Wheezing','Cough','Fatigue']
    # try to use sample stats if any uploaded_file provided in addition
    sample_df = None
    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            sample_df = read_csv_flexible(uploaded_file)
        except Exception:
            sample_df = None
    inputs = render_inputs_for_columns(preset, sample_df=sample_df)

# ----------------- Preview feature vector -------------------------------------

st.markdown('---')
if st.button('Preview feature vector'):
    # determine header order to display
    header_order = list(df.columns) if mode.startswith('Dynamic') else ['Age','Sex','BMI','Glucose','SystolicBP','DiastolicBP','Smoking','ChestPain','Wheezing','Cough','Fatigue']
    fv = [encode_value_for_model(col, inputs[col]) for col in header_order]
    st.write('Feature vector (order shown below):')
    st.write(fv)
    st.write('Header order:')
    st.write(header_order)

    # option to save as csv
    csv_export = st.checkbox('Save feature vector as CSV')
    if csv_export:
        out_df = pd.DataFrame([fv], columns=header_order)
        csv_bytes = out_df.to_csv(index=False).encode('utf-8')
        st.download_button('Download feature vector CSV', csv_bytes, file_name='feature_vector.csv', mime='text/csv')

# ----------------- Optional: load model and predict ----------------------------

st.markdown('---')
with st.expander('Optional: Load trained model and run prediction'):
    if uploaded_model is None:
        st.info('Upload a pickled model file containing a dict with keys: {"model","features"} (optional "scaler").')
    else:
        try:
            uploaded_model.seek(0)
            model_obj = pickle.load(uploaded_model)
            if not isinstance(model_obj, dict) or 'model' not in model_obj or 'features' not in model_obj:
                st.error('Pickle must contain a dict with keys "model" and "features". If you used my training script the dict will match.')
            else:
                st.success('Model loaded. Expected features:')
                st.write(model_obj['features'])
                # prepare X in model order
                model_features = model_obj['features']
                X = []
                for mf in model_features:
                    if mf in inputs:
                        X.append(encode_value_for_model(mf, inputs[mf]))
                    else:
                        st.warning(f'Feature "{mf}" expected by model not present in current UI. Using 0 fallback.')
                        X.append(0.0)
                X = np.array(X).reshape(1, -1)
                # scaling
                if 'scaler' in model_obj and model_obj['scaler'] is not None:
                    try:
                        Xs = model_obj['scaler'].transform(X)
                    except Exception as e:
                        st.warning('Failed to transform with scaler: ' + str(e) + '. Predicting without scaler.')
                        Xs = X
                else:
                    Xs = X
                ypred = model_obj['model'].predict(Xs)
                st.write('Predicted class:', int(ypred[0]))
                if hasattr(model_obj['model'], 'predict_proba'):
                    st.write('Probabilities:')
                    st.write(model_obj['model'].predict_proba(Xs).tolist())
        except Exception as e:
            st.error('Failed to load model: ' + str(e))

st.markdown('---')
st.caption('This UI will match the CSV header order or use the 11-feature preset. Ensure your training script saves the model with the same feature order to avoid mismatches.')
