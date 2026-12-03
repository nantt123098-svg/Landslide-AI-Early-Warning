
import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest
from datetime import datetime, timezone

st.set_page_config(
    page_title="Landslide Early Warning System",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Landslide Early Warning System")
st.caption("Live Weather Monitoring | AI Anomaly Detection")

# ---------------- LOCATION SEARCH ----------------

@st.cache_data(ttl=3600)
def get_location(city):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {
        "name": city,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()

    results = response.json().get("results", [])

    if not results:
        return None

    return results[0]


# ---------------- WEATHER DATA ----------------

@st.cache_data(ttl=600)
def get_weather(latitude, longitude):
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "wind_speed_10m"
        ),
        "hourly": (
            "precipitation,"
            "relative_humidity_2m,"
            "soil_moisture_0_to_7cm,"
            "temperature_2m"
        ),
        "forecast_days": 3,
        "past_days": 2,
        "timezone": "auto"
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    return response.json()


# ---------------- SIDEBAR ----------------

st.sidebar.header("📍 Location")

city = st.sidebar.text_input("Enter location", "Ooty")

if st.sidebar.button("Get Live Data"):
    st.cache_data.clear()

try:
    location = get_location(city)

    if location is None:
        st.error("Location not found. Try another city.")
        st.stop()

    latitude = location["latitude"]
    longitude = location["longitude"]

    weather = get_weather(latitude, longitude)

except requests.RequestException as error:
    st.error(f"Unable to retrieve live weather data: {error}")
    st.stop()

except Exception as error:
    st.error(f"Something went wrong: {error}")
    st.stop()

current = weather["current"]
hourly = weather["hourly"]

st.success(
    f"Monitoring: {location['name']}, "
    f"{location.get('admin1', '')}, "
    f"{location.get('country', '')}"
)

# ---------------- CURRENT CONDITIONS ----------------

temperature = current.get("temperature_2m", 0)
humidity = current.get("relative_humidity_2m", 0)
current_rain = current.get("precipitation", 0)
wind = current.get("wind_speed_10m", 0)

col1, col2, col3, col4 = st.columns(4)

col1.metric("🌡️ Temperature", f"{temperature} °C")
col2.metric("💧 Humidity", f"{humidity} %")
col3.metric("🌧️ Current Rain", f"{current_rain} mm")
col4.metric("💨 Wind Speed", f"{wind} km/h")

# ---------------- DATA PROCESSING ----------------

df = pd.DataFrame({
    "Time": pd.to_datetime(hourly["time"]),
    "Rainfall": hourly["precipitation"],
    "Humidity": hourly["relative_humidity_2m"],
    "Temperature": hourly["temperature_2m"]
})

soil_values = hourly.get("soil_moisture_0_to_7cm")

if soil_values:
    df["Soil Moisture"] = soil_values
else:
    df["Soil Moisture"] = np.nan

now = pd.Timestamp.now(tz="UTC").tz_convert(None)

past_data = df[df["Time"] <= now].tail(24)
future_data = df[df["Time"] > now].head(24)

rain_24h = float(past_data["Rainfall"].sum())
forecast_rain = float(future_data["Rainfall"].sum())

soil_data = past_data["Soil Moisture"].dropna()

soil_moisture = (
    float(soil_data.iloc[-1] * 100)
    if not soil_data.empty else None
)

# ---------------- AI ANOMALY DETECTION ----------------

features = ["Rainfall", "Humidity", "Temperature"]

if soil_moisture is not None:
    features.append("Soil Moisture")

training_data = df[features].dropna()

anomaly_detected = False

if len(training_data) >= 24:
    model = IsolationForest(
        n_estimators=100,
        contamination=0.10,
        random_state=42
    )

    model.fit(training_data)

    latest_data = training_data.tail(1)

    prediction = model.predict(latest_data)[0]

    anomaly_detected = prediction == -1

# ---------------- RISK INDICATOR ----------------

risk_score = 0

if rain_24h >= 100:
    risk_score += 2
elif rain_24h >= 50:
    risk_score += 1

if forecast_rain >= 100:
    risk_score += 2
elif forecast_rain >= 50:
    risk_score += 1

if humidity >= 90:
    risk_score += 1

if soil_moisture is not None:
    if soil_moisture >= 45:
        risk_score += 2
    elif soil_moisture >= 30:
        risk_score += 1

if anomaly_detected:
    risk_score += 1

if risk_score >= 5:
    risk_level = "HIGH"
elif risk_score >= 2:
    risk_level = "MEDIUM"
else:
    risk_level = "LOW"

# ---------------- DASHBOARD ----------------

st.divider()
st.header("🤖 AI Monitoring Results")

col1, col2 = st.columns(2)

with col1:
    st.metric("Past 24 Hours Rainfall", f"{rain_24h:.1f} mm")
    st.metric("Next 24 Hours Forecast Rain", f"{forecast_rain:.1f} mm")

with col2:
    if soil_moisture is not None:
        st.metric("Estimated Surface Soil Moisture", f"{soil_moisture:.1f}%")
    else:
        st.metric("Soil Moisture", "Unavailable")

    st.metric(
        "AI Anomaly Detection",
        "Anomaly Detected" if anomaly_detected else "No Anomaly Detected"
    )

if risk_level == "HIGH":
    st.error("🔴 HIGH RISK INDICATOR")
elif risk_level == "MEDIUM":
    st.warning("🟠 MEDIUM RISK INDICATOR")
else:
    st.success("🟢 LOW RISK INDICATOR")

st.progress(min(risk_score / 7, 1.0))

# ---------------- CHARTS ----------------

st.divider()
st.header("📊 Weather Analysis")

chart1 = px.line(
    df,
    x="Time",
    y="Rainfall",
    title="Hourly Rainfall (mm)"
)

st.plotly_chart(chart1, use_container_width=True)

chart2 = px.line(
    df,
    x="Time",
    y="Humidity",
    title="Relative Humidity (%)"
)

st.plotly_chart(chart2, use_container_width=True)

if df["Soil Moisture"].notna().any():
    chart3 = px.line(
        df,
        x="Time",
        y="Soil Moisture",
        title="Surface Soil Moisture"
    )

    st.plotly_chart(chart3, use_container_width=True)

# ---------------- REPORT ----------------

st.divider()
st.header("📋 System Report")

report = pd.DataFrame({
    "Parameter": [
        "Location",
        "Temperature",
        "Humidity",
        "Current Rainfall",
        "Past 24h Rainfall",
        "Next 24h Forecast Rainfall",
        "AI Anomaly",
        "Risk Indicator"
    ],
    "Value": [
        location["name"],
        f"{temperature} °C",
        f"{humidity} %",
        f"{current_rain} mm",
        f"{rain_24h:.1f} mm",
        f"{forecast_rain:.1f} mm",
        str(anomaly_detected),
        risk_level
    ]
})

st.dataframe(report, use_container_width=True)

st.download_button(
    "⬇️ Download Report",
    report.to_csv(index=False),
    file_name="landslide_monitoring_report.csv",
    mime="text/csv"
)

st.caption(
    "Educational prototype. Weather anomalies and threshold indicators "
    "are not validated landslide predictions. Soil moisture is optional "
    "gridded weather data, not a ground sensor measurement. "
    "Do not use this system for emergency decisions."
)
