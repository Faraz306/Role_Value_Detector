import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge

# 1. Your Base Datasets (Representing standard base entries)
df_canada = pd.DataFrame({
    "Job_Role": ["Data Engineer", "Web Developer", "Software Engineer", "DevOps", "ML Engineer", "Data Scientist",
                 "Ethical Hacker", "App Developer", "Game Developer", "Threat Hunter", "AppSec Engineer",
                 "Cybersecurity Analyst"],
    "Country": ["Canada"] * 12,
    "Salary_USD": [98000, 88000, 105000, 110000, 135000, 102000, 105000, 96000, 91000, 112000, 118000, 89000],
    "Avg_Exp_Years": [3] * 12
})

df_us = pd.DataFrame({
    "Job_Role": ["Data Engineer", "Web Developer", "Software Engineer", "DevOps", "ML Engineer", "Data Scientist",
                 "Ethical Hacker", "App Developer", "Game Developer", "Threat Hunter", "AppSec Engineer",
                 "Cybersecurity Analyst"],
    "Country": ["United States"] * 12,
    "Salary_USD": [150000, 145000, 180000, 170000, 200000, 150000, 140000, 175000, 135000, 155000, 165000, 120000],
    "Avg_Exp_Years": [4] * 12
})

df_uk = pd.DataFrame({
    "Job_Role": ["Data Engineer", "Web Developer", "Software Engineer", "DevOps", "ML Engineer", "Data Scientist",
                 "Ethical Hacker", "App Developer", "Game Developer", "Threat Hunter", "AppSec Engineer",
                 "Cybersecurity Analyst"],
    "Country": ["United Kingdom"] * 12,
    "Salary_USD": [92812, 79636, 87011, 88751, 105000, 92812, 90500, 93972, 82000, 82000, 96000, 78000],
    "Avg_Exp_Years": [3] * 12
})

df_india = pd.DataFrame({
    "Job_Role": ["Data Engineer", "Web Developer", "Software Engineer", "DevOps", "ML Engineer", "Data Scientist",
                 "Ethical Hacker", "App Developer", "Game Developer", "Threat Hunter", "AppSec Engineer",
                 "Cybersecurity Analyst"],
    "Country": ["India"] * 12,
    "Salary_USD": [18500, 11000, 16000, 21000, 32000, 19800, 18200, 14500, 13000, 24500, 26000, 12500],
    "Avg_Exp_Years": [2] * 12
})

# Combine everything
df_global = pd.concat([df_canada, df_us, df_uk, df_india], ignore_index=True)

# 2. ML PREPARATION
X = pd.get_dummies(df_global[['Job_Role', 'Country']], drop_first=False)
X['Avg_Exp_Years'] = df_global['Avg_Exp_Years']
y = df_global['Salary_USD']

# Train Ridge Regression Model
model = Ridge(alpha=1.0)
model.fit(X, y)

# 3. STREAMLIT FRONTEND
st.title("Yamaan Faraz YF Jobs VALUE PREDICTION (True ML)")

country = st.selectbox("Choose your country", ['Canada', 'India', 'United States', 'United Kingdom'])
role = st.selectbox("Choose your role", df_global['Job_Role'].unique())
user_exp = st.slider("Select your exact experience level (Years)", 0.0, 15.0, 3.5, step=0.5)

# ✨ FIXED: Moved the selectbox here so choosing options won't hide your prediction numbers!
time_frame = st.selectbox("Show payment as:", ["Per Year", "Per Month", "Per Hour"])

if st.button("Predict Unknown Value"):
    # Build a blank profile matching our training setup rows
    input_profile = pd.DataFrame(columns=X.columns)
    input_profile.loc[0] = 0

    # Set the input parameters dynamically
    input_profile[f"Country_{country}"] = 1
    input_profile[f"Job_Role_{role}"] = 1
    input_profile["Avg_Exp_Years"] = user_exp

    # 1. Run the ML model prediction to get the yearly salary array
    predicted_yearly = model.predict(input_profile)[0] # Added [0] to extract the single number out of the numpy array

    # 2. Simple Math Conversion
    if time_frame == "Per Year":
        display_salary = predicted_yearly
    elif time_frame == "Per Month":
        display_salary = predicted_yearly / 12
    else:
        display_salary = predicted_yearly / 2000

    # 3. Show the clean result
    st.metric(
        label=f"Predicted Compensation ({time_frame})",
        value=f"${display_salary:,.2f} USD"
    )
