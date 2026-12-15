import os
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Diabetes Prediction | Perceptron & ANN", page_icon="🩺", layout="wide")

st.title("🩺 Diabetes Prediction")
st.caption("Compare the custom Sigmoid Perceptron and Artificial Neural Network from your Jupyter notebooks.")

st.info(
    "This is an educational machine-learning demonstration, not a medical diagnosis. "
    "Predictions depend on the dataset and training process."
)

FEATURE_HINT = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

@st.cache_data
def read_csv_bytes(file_bytes):
    import io
    return pd.read_csv(io.BytesIO(file_bytes))

def prepare_data(df):
    if "Outcome" not in df.columns:
        raise ValueError("The uploaded CSV must contain a target column named 'Outcome' (0 or 1).")
    if df["Outcome"].isna().any():
        raise ValueError("The Outcome column contains missing values. Please clean the dataset first.")
    y = pd.to_numeric(df["Outcome"], errors="coerce")
    if y.isna().any() or not set(y.unique()).issubset({0, 1}):
        raise ValueError("Outcome must contain only 0 and 1.")
    X = df.drop(columns=["Outcome"]).copy()
    if X.shape[1] == 0:
        raise ValueError("No input feature columns were found.")
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("Feature columns must be numeric and cannot contain missing/non-numeric values.")
    if len(df) < 20:
        raise ValueError("Please upload a dataset with at least 20 rows.")
    if y.nunique() != 2:
        raise ValueError("The dataset must contain both Outcome classes: 0 and 1.")
    return X, y.astype(int)

class SigmoidPerceptron:
    # Same model structure and gradient update as perceptron.ipynb
    def __init__(self, input_size, random_state=42):
        rng = np.random.default_rng(random_state)
        self.weights = rng.standard_normal(input_size)
        self.bias = float(rng.standard_normal())

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def predict_probability(self, inputs):
        return self.sigmoid(np.dot(inputs, self.weights) + self.bias)

    def fit(self, inputs, targets, learning_rate=0.2, num_iters=100):
        for _ in range(num_iters):
            for input_vector, target in zip(inputs, targets):
                prediction = self.predict_probability(input_vector)
                error = target - prediction
                grad_w = error * prediction * (1 - prediction) * input_vector
                self.weights += learning_rate * grad_w
                grad_b = error * prediction * (1 - prediction)
                self.bias += learning_rate * grad_b

def train_perceptron(X_train, y_train):
    model = SigmoidPerceptron(X_train.shape[1])
    model.fit(X_train, y_train, learning_rate=0.2, num_iters=100)
    return model

def train_ann(X_train, y_train):
    # Same dense-layer layout as Ann.ipynb: 16 -> 8 -> 4 -> 1
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Input
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow is not installed or could not load. Check requirements.txt and Binder build logs."
        ) from exc

    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(16, activation="relu"),
        Dense(8, activation="relu"),
        Dense(4, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)
    return model

def show_prediction_form(model_name, feature_names, scaler, model, is_ann=False):
    st.subheader(f"{model_name} — Try a prediction")
    with st.form(f"predict_{model_name}"):
        cols = st.columns(2)
        values = {}
        for i, feature in enumerate(feature_names):
            with cols[i % 2]:
                default = 0.0
                if feature.lower() == "age":
                    default = 30.0
                elif feature.lower() == "bmi":
                    default = 25.0
                elif feature.lower() == "glucose":
                    default = 100.0
                values[feature] = st.number_input(feature, value=float(default), format="%.3f")
        submitted = st.form_submit_button("Predict outcome", type="primary", use_container_width=True)
    if submitted:
        row = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
        scaled = scaler.transform(row)
        if is_ann:
            probability = float(model.predict(scaled, verbose=0).ravel()[0])
        else:
            probability = float(model.predict_probability(scaled[0]))
        prediction = int(probability >= 0.5)
        a, b = st.columns(2)
        with a:
            st.metric("Model output", "Outcome 1" if prediction else "Outcome 0")
        with b:
            st.metric("Estimated model probability", f"{probability * 100:.1f}%")
        if prediction == 1:
            st.warning("The model predicts class 1 (Outcome = 1).")
        else:
            st.success("The model predicts class 0 (Outcome = 0).")
        st.caption("This is a model output, not a clinical risk assessment or diagnosis.")

with st.sidebar:
    st.header("1. Upload dataset")
    uploaded = st.file_uploader("Upload your diabetes CSV", type=["csv"])
    st.caption("Use the CSV used by your notebooks. It must have an 'Outcome' column containing 0 and 1.")
    st.header("2. Training options")
    test_size = st.slider("Test data proportion", 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42)
    train_button = st.button("Train both models", type="primary", use_container_width=True)

if uploaded is None:
    st.markdown("### Get started")
    st.write(
        "Upload the CSV dataset used for your Perceptron/ANN notebooks. "
        "The ZIP you shared contained the two notebooks but did not include the CSV datasets, "
        "so the app asks you to provide the dataset here."
    )
    st.code("Required target column: Outcome\nAllowed target values: 0 and 1")
    st.stop()

try:
    df = read_csv_bytes(uploaded.getvalue())
    X, y = prepare_data(df)
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.success(f"Dataset loaded: {len(df)} rows · {X.shape[1]} input features")
with st.expander("Preview dataset"):
    st.dataframe(df.head(10), use_container_width=True)
st.write("**Input features:** " + ", ".join(X.columns.astype(str)))

if "trained_bundle" not in st.session_state:
    st.session_state.trained_bundle = None

if train_button:
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=float(test_size), random_state=int(random_state), stratify=y
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        with st.spinner("Training the Sigmoid Perceptron..."):
            perceptron = train_perceptron(X_train_scaled, y_train.to_numpy())
        p_prob = np.array([perceptron.predict_probability(row) for row in X_test_scaled])
        p_pred = (p_prob >= 0.5).astype(int)
        p_accuracy = accuracy_score(y_test, p_pred)

        with st.spinner("Training the ANN (this may take a little while)..."):
            ann = train_ann(X_train_scaled, y_train.to_numpy())
        a_prob = ann.predict(X_test_scaled, verbose=0).ravel()
        a_pred = (a_prob >= 0.5).astype(int)
        a_accuracy = accuracy_score(y_test, a_pred)

        st.session_state.trained_bundle = {
            "features": list(X.columns),
            "scaler": scaler,
            "perceptron": perceptron,
            "ann": ann,
            "y_test": y_test.to_numpy(),
            "p_pred": p_pred,
            "a_pred": a_pred,
            "p_accuracy": p_accuracy,
            "a_accuracy": a_accuracy,
        }
        st.success("Both models trained successfully!")
    except Exception as exc:
        st.error(f"Training failed: {exc}")
        st.exception(exc)

bundle = st.session_state.trained_bundle
if bundle is not None:
    if list(X.columns) != bundle["features"]:
        st.warning("The uploaded dataset's feature columns differ from the dataset used to train the current models. Click Train both models again.")
        st.stop()

    st.header("Model performance")
    c1, c2 = st.columns(2)
    c1.metric("Sigmoid Perceptron accuracy", f"{bundle['p_accuracy'] * 100:.2f}%")
    c2.metric("ANN accuracy", f"{bundle['a_accuracy'] * 100:.2f}%")

    tab1, tab2 = st.tabs(["Sigmoid Perceptron", "Artificial Neural Network"])
    with tab1:
        st.write("Custom sigmoid perceptron implementation based on `perceptron.ipynb`.")
        st.code(classification_report(bundle["y_test"], bundle["p_pred"], zero_division=0))
        st.write("Confusion matrix")
        st.dataframe(pd.DataFrame(
            confusion_matrix(bundle["y_test"], bundle["p_pred"]),
            index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]
        ))
        show_prediction_form("Sigmoid Perceptron", bundle["features"], bundle["scaler"], bundle["perceptron"])
    with tab2:
        st.write("ANN architecture based on `Ann.ipynb`: Dense(16) → Dense(8) → Dense(4) → Dense(1).")
        st.code(classification_report(bundle["y_test"], bundle["a_pred"], zero_division=0))
        st.write("Confusion matrix")
        st.dataframe(pd.DataFrame(
            confusion_matrix(bundle["y_test"], bundle["a_pred"]),
            index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]
        ))
        show_prediction_form("Artificial Neural Network", bundle["features"], bundle["scaler"], bundle["ann"], is_ann=True)

st.caption("Educational prototype only. Do not use this app to make medical decisions.")
