import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Smart Agriculture", layout="centered")

# -------------------------------
# Custom CSS
# -------------------------------
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(to right, #1e3c72, #2a5298);
        color: white;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 50px;
        width: 100%;
        font-size: 18px;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("cropdata_updated.csv")

# -------------------------------
# Encoding
# -------------------------------
le_crop = LabelEncoder()
le_soil = LabelEncoder()
le_stage = LabelEncoder()

df['crop ID'] = le_crop.fit_transform(df['crop ID'])
df['soil_type'] = le_soil.fit_transform(df['soil_type'])
df['Seedling Stage'] = le_stage.fit_transform(df['Seedling Stage'])

# -------------------------------
# Features & Target
# -------------------------------
X = df[['crop ID', 'soil_type', 'Seedling Stage', 'MOI', 'temp', 'humidity']]
y = df['result']   # Already numeric (0/1)

# -------------------------------
# Model
# -------------------------------
model = RandomForestClassifier()
model.fit(X, y)

# -------------------------------
# UI
# -------------------------------
st.title("🌱 Smart_Agriculture_Prediction_System")
st.write("Enter crop and environmental details to check suitability")

st.info("💡 Tip: Use moderate values for better crop growth prediction")

# -------------------------------
# Inputs
# -------------------------------
crop = st.selectbox("🌾 Select Crop", le_crop.classes_)
soil = st.selectbox("🧪 Select Soil Type", le_soil.classes_)
stage = st.selectbox("🌿 Seedling Stage", le_stage.classes_)

moi = st.slider("💧 Moisture (MOI)", float(df['MOI'].min()), float(df['MOI'].max()))
temp = st.slider("🌡 Temperature", float(df['temp'].min()), float(df['temp'].max()))
humidity = st.slider("💨 Humidity", float(df['humidity'].min()), float(df['humidity'].max()))

# Encode inputs
crop_enc = le_crop.transform([crop])[0]
soil_enc = le_soil.transform([soil])[0]
stage_enc = le_stage.transform([stage])[0]

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict"):
    input_data = [[crop_enc, soil_enc, stage_enc, moi, temp, humidity]]
    prediction = model.predict(input_data)

    # ✅ FIXED HERE (no .lower error)
    if prediction[0] == 1:
        st.success(f"✅ Suitable Conditions for {crop}")
    else:
        st.error(f"⚠️ Not Suitable Conditions for {crop}")

    # Debug (optional)
    st.write("Input Data:", input_data)
    st.write("Prediction Value:", prediction[0])

# -------------------------------
# Graphs Section
# -------------------------------
st.subheader("📊 Data Visualization")

# Temperature vs Result
fig1 = plt.figure()
plt.scatter(df['temp'], df['result'])
plt.xlabel("Temperature")
plt.ylabel("Result")
plt.title("Temperature vs Crop Suitability")
st.pyplot(fig1)

# Moisture vs Result
fig2 = plt.figure()
plt.scatter(df['MOI'], df['result'])
plt.xlabel("Moisture (MOI)")
plt.ylabel("Result")
plt.title("Moisture vs Crop Suitability")
st.pyplot(fig2)

# Humidity vs Result
fig3 = plt.figure()
plt.scatter(df['humidity'], df['result'])
plt.xlabel("Humidity")
plt.ylabel("Result")
plt.title("Humidity vs Crop Suitability")
st.pyplot(fig3)

# -------------------------------
# Histogram
# -------------------------------
st.subheader("📈 Feature Distribution")

fig4 = plt.figure()
df['temp'].hist()
plt.title("Temperature Distribution")
st.pyplot(fig4)