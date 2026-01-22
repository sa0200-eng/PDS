import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

st.set_page_config(layout="wide")

st.title("AI-Based PDS Monitoring Dashboard")

# Assuming PDS.csv is in the same directory or accessible path
# You might need to upload PDS.csv to your Colab environment or specify its path.
try:
    files = pd.read_csv("PDS.csv")
except FileNotFoundError:
    st.error("Error: PDS.csv not found. Please upload the file or check the path.")
    st.stop()

# Strip whitespace from column names
files.columns = files.columns.str.strip()

# Define columns for the Isolation Forest model
columns_for_model = files[['RICE','DRY FRUITS','WHEAT','SUGAR','BENEFICARIES']]

# Train Isolation Forest model
make = IsolationForest(contamination=0.15, random_state=42)
files['Edge Case'] = make.fit_predict(columns_for_model)
files['Edge Case'] = files['Edge Case'].map({1:'Regular', -1:'Irregular'})

st.subheader("PDS Transactions")
st.dataframe(files)

st.subheader("Irregular Records")
irregular_records = files[files['Edge Case']=="Irregular"]
st.dataframe(irregular_records)

if not irregular_records.empty:
    st.error("⚠ Alert: Irregular PDS activity detected!")
