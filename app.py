
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Silicon Supply Chain Risk Dashboard", layout="wide")
st.title("Integrated Supply Chain Risk Management Framework – Silicon Commodity")

df = pd.read_csv("silicon_integrated_supply_chain_dataset_10yr.csv")

st.sidebar.header("Scenario Controls")
energy_shock = st.sidebar.slider("Energy Price Shock (Crude Oil)", 0.8, 1.5, 1.0, 0.05)
trade_shock = st.sidebar.slider("Trade Restriction Severity", 0.0, 1.0, 0.3, 0.05)
year = st.sidebar.selectbox("Select Year", df["Year"])

df["Adjusted_Crude"] = df["Crude_Oil_Price_USD_per_bbl"] * energy_shock
df["Adjusted_Trade_Risk"] = df["Trade_Restriction_Index"] + trade_shock

row = df[df.Year == year].iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Silicon Price (USD/t)", int(row.Silicon_Price_USD_per_t))
c2.metric("Import Dependency", round(row.Import_Dependency_Ratio,2))
c3.metric("Trade Risk Index", round(row.Adjusted_Trade_Risk,2))
c4.metric("Energy Shocked Crude", round(row.Adjusted_Crude,1))

st.subheader("Silicon Price Trend")
fig, ax = plt.subplots()
ax.plot(df.Year, df.Silicon_Price_USD_per_t, marker="o")
st.pyplot(fig)

st.subheader("Commodity Correlation")
corr = df[["Silicon_Price_USD_per_t","Crude_Oil_Price_USD_per_bbl","Copper_Price_USD_per_t","Gold_Price_USD_per_oz"]].corr()
st.dataframe(corr.style.background_gradient(cmap="coolwarm"))

df["Price_Risk"] = df.Silicon_Price_USD_per_t.pct_change().rolling(3).std()
df["Supply_Risk"] = df.Import_Dependency_Ratio
df["Market_Risk"] = abs(df.Silicon_Price_USD_per_t.corr(df.Adjusted_Crude))
df["Trade_Risk"] = df.Adjusted_Trade_Risk

df["SSCRI"] = 0.30*df.Price_Risk.fillna(0)+0.25*df.Supply_Risk+0.25*df.Market_Risk+0.20*df.Trade_Risk

def label(x):
    if x < 0.30: return "Low"
    if x < 0.55: return "Medium"
    return "High"

df["Risk_Level"] = df.SSCRI.apply(label)
st.subheader("Supply Chain Risk Level")
st.success(df[df.Year==year].Risk_Level.values[0])

features = ["Silicon_Production_t","Silicon_Consumption_t","Adjusted_Crude","Copper_Price_USD_per_t","Trade_Risk"]
X = df[features]
y = df["Silicon_Price_USD_per_t"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(X_scaled, y)

future = np.array([[310000,390000,110,9200,0.6]])
pred = model.predict(scaler.transform(future))[0]

st.subheader("Predicted Silicon Price (Next Year)")
st.info(f"USD {int(pred)} per ton")
