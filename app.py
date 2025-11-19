import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Load models and preprocess bundle ----------
@st.cache_resource
def load_all():
    rf_model = joblib.load("./models/randomforest1.joblib")
    lr_model = joblib.load("./models/logisticregression1.joblib")
    preprocess_bundle = joblib.load("./models/preprocess1.joblib")
    clust_pipe = joblib.load("./models/lifestyle_cluster_model.joblib")
    return rf_model, lr_model, preprocess_bundle, clust_pipe

rf_model, lr_model, preprocess_bundle, clust_pipe = load_all()

scaler = preprocess_bundle["scaler"]
label_encoders = preprocess_bundle["label_encoders"]
feature_columns = preprocess_bundle["feature_columns"]
numerical_cols = preprocess_bundle["numerical_cols"]

# ---------- Helpers ----------
def calculate_bmi_and_category(weight, height):
    bmi = weight / (height ** 2)
    if bmi < 18.5:
        cat = "Insufficient"
        msg = "You are underweight. Consider improving nutrition and consulting with a professional."
    elif bmi < 25:
        cat = "Normal"
        msg = "You are in a healthy range. Keep maintaining your current lifestyle."
    elif bmi < 30:
        cat = "Overweight"
        msg = "You are at risk of obesity. Consider adjusting diet and increasing activity."
    else:
        cat = "Obese"
        msg = "You are in the obese range. Strongly consider lifestyle changes and medical advice."
    return bmi, cat, msg

def replace_to_digi(att):
    return att.replace({'yes': 1, 'no': 0})

def predict_obesity_probs(model, scaler, label_encoders, feature_columns, numerical_cols, input_data):
    """
    Predict probabilities for 4 classes:
    0 = Insufficient, 1 = Normal, 2 = Overweight, 3 = Obese
    """
    # Build DataFrame and enforce same column order as training
    input_df = pd.DataFrame([input_data])
    input_df = input_df[feature_columns].copy()

    # Manual mappings
    input_df['family_history_with_overweight'] = replace_to_digi(input_df['family_history_with_overweight'])
    input_df['FAVC'] = replace_to_digi(input_df['FAVC'])
    input_df['SMOKE'] = replace_to_digi(input_df['SMOKE'])
    input_df['SCC'] = replace_to_digi(input_df['SCC'])
    input_df['Gender'] = input_df['Gender'].replace({'Male': 1, 'Female': 0})
    input_df['CAEC'] = input_df['CAEC'].replace({'Always': 3, 'Frequently': 2, 'Sometimes': 1, 'no': 0})
    input_df['CALC'] = input_df['CALC'].replace({'Always': 3, 'Frequently': 2, 'Sometimes': 1, 'no': 0})

    # Encode any remaining strings with label_encoders (if any)
    for column in input_df.select_dtypes(include=['object']).columns:
        if column in label_encoders:
            try:
                input_df[column] = label_encoders[column].transform(input_df[column])
            except ValueError:
                input_df[column] = 0  # fallback for unseen labels

    # Scale numeric columns
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

    # Get probabilities for 4 classes: [Insufficient, Normal, Overweight, Obese]
    probs = model.predict_proba(input_df)[0]
    return probs

def plot_donut_chart(probs, labels):
    fig, ax = plt.subplots(figsize=(4, 4))
    wedges, texts, autotexts = ax.pie(
        probs,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        wedgeprops={'width': 0.4}
    )
    ax.axis('equal')
    return fig

# ---------- Streamlit UI ----------
st.title("Obesity Risk & BMI Assessment App 🩺")

# Model choice
model_choice = st.sidebar.selectbox(
    "Choose prediction model",
    ["Random Forest", "Logistic Regression", "Lifestyle Cluster (KMeans)"]
)

st.sidebar.write(f"Using: **{model_choice}**")

st.subheader("Enter your information")

gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=1, max_value=100, value=30)
height = st.number_input("Height (meters)", min_value=1.0, max_value=2.5, value=1.70, step=0.01)
weight = st.number_input("Weight (kg)", min_value=20.0, max_value=250.0, value=70.0, step=0.5)
family_history = st.selectbox("Family history with overweight", ['yes', 'no'])
favc = st.selectbox("Frequent high caloric food (FAVC)?", ['yes', 'no'])
fcvc = st.slider("Vegetable consumption (FCVC)", 1.0, 3.0, 2.0, 0.5)
ncp = st.slider("Number of meals per day (NCP)", 1.0, 4.0, 3.0, 1.0)
caec = st.selectbox("Food between meals (CAEC)", ['no', 'Sometimes', 'Frequently', 'Always'])
smoke = st.selectbox("Do you smoke? (SMOKE)", ['yes', 'no'])
ch2o = st.slider("Water intake (CH2O)", 1.0, 3.0, 2.0, 0.5)
scc = st.selectbox("Monitor calorie intake? (SCC)", ['yes', 'no'])
faf = st.slider("Physical activity (FAF)", 0.0, 3.0, 1.0, 0.5)
tue = st.slider("Screen time (TUE)", 0.0, 3.0, 1.0, 0.5)
calc = st.selectbox("Alcohol consumption (CALC)", ['no', 'Sometimes', 'Frequently', 'Always'])
mtrans = st.selectbox("Transportation (MTRANS)", ['Automobile', 'Motorbike', 'Bike', 'Walking', 'Public_Transportation'])

if st.button("Analyze"):
    # 1) BMI info (always)
    bmi, bmi_cat, bmi_msg = calculate_bmi_and_category(weight, height)

    st.subheader("BMI Result")
    st.write(f"**BMI:** {bmi:.1f}")
    st.write(f"**BMI Category:** {bmi_cat}")
    st.info(bmi_msg)

    # Common person dict for supervised models
    person = {
        'Gender': gender,
        'Age': float(age),
        'Height': float(height),
        'Weight': float(weight),
        'family_history_with_overweight': family_history,
        'FAVC': favc,
        'FCVC': float(fcvc),
        'NCP': float(ncp),
        'CAEC': caec,
        'SMOKE': smoke,
        'CH2O': float(ch2o),
        'SCC': scc,
        'FAF': float(faf),
        'TUE': float(tue),
        'CALC': calc,
        'MTRANS': mtrans
    }

    # Lifestyle df for cluster model
    lifestyle_df = pd.DataFrame([{
        'FAVC': favc,
        'FCVC': float(fcvc),
        'NCP': float(ncp),
        'CAEC': caec,
        'SMOKE': smoke,
        'CH2O': float(ch2o),
        'SCC': scc,
        'FAF': float(faf),
        'TUE': float(tue),
        'CALC': calc,
        'MTRANS': mtrans
    }])

    if model_choice in ["Random Forest", "Logistic Regression"]:
        # choose model
        model = rf_model if model_choice == "Random Forest" else lr_model

        probs = predict_obesity_probs(
            model, scaler, label_encoders,
            feature_columns, numerical_cols,
            person
        )

        # 4 classes: Underweight, Normal, Overweight, Obese
        labels = ["Insufficient", "Normal", "Overweight", "Obese"]
        p0, p1, p2, p3 = probs

        st.subheader(f"Predicted obesity group ({model_choice})")
        st.write(f"**Insufficient:** {p0:.1%}")
        st.write(f"**Normal:** {p1:.1%}")
        st.write(f"**Overweight:** {p2:.1%}")
        st.write(f"**Obese:** {p3:.1%}")

        fig = plot_donut_chart(probs, labels)
        st.pyplot(fig)

    else:  # Lifestyle Cluster (KMeans)
        cluster_id = int(clust_pipe.predict(lifestyle_df)[0])
        st.subheader("Lifestyle Cluster Result")
        st.write(f"**Assigned lifestyle cluster:** {cluster_id}")

        cluster_descriptions = {
            0: "Cluster 0: Mixed lifestyle with high overweight/obesity. Risk is moderately high.",
            1: "Cluster 1: Relatively healthier lifestyle. Lowest obesity risk among clusters.",
            2: "Cluster 2: Unhealthy eating and low activity. High obesity risk.",
            3: "Cluster 3: Very unhealthy lifestyle with a high proportion of severe obesity."
        }

        desc = cluster_descriptions.get(cluster_id, "No description available for this cluster.")
        st.info(desc)