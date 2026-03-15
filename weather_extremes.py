import streamlit as st
import pandas as pd
import requests
import plotly.express as px
from prophet import Prophet

st.set_page_config(page_title="Weather Extremes Prediction", layout="wide")
st.title("🌡 Weather Extremes Prediction Dashboard")

# -----------------------------
# 1️⃣ User Inputs
# -----------------------------
city = st.text_input("Enter City", "London")
start_date = st.date_input("Start Date", pd.to_datetime("2023-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("2026-03-15"))

# -----------------------------
# 2️⃣ Get Latitude & Longitude from Open-Meteo
# -----------------------------
@st.cache_data
def get_lat_lon(city):
    url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}"
    res = requests.get(url).json()
    if "results" in res:
        return res["results"][0]["latitude"], res["results"][0]["longitude"]
    else:
        return None, None

lat, lon = get_lat_lon(city)

if lat is None:
    st.error("City not found!")
else:
    st.success(f"{city}: Latitude={lat}, Longitude={lon}")

    # -----------------------------
    # 3️⃣ Fetch Historical Weather Data in Chunks
    # -----------------------------
    @st.cache_data
    def fetch_weather_full(lat, lon, start_date, end_date):
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        df_list = []

        while start <= end:
            chunk_end = min(start + pd.DateOffset(years=1) - pd.DateOffset(days=1), end)
            url = (
                f"https://archive-api.open-meteo.com/v1/archive?"
                f"latitude={lat}&longitude={lon}&start_date={start.date()}&end_date={chunk_end.date()}"
                f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=auto"
            )
            res = requests.get(url).json()
            df_chunk = pd.DataFrame(res["daily"])
            df_list.append(df_chunk)
            start = chunk_end + pd.DateOffset(days=1)

        df_full = pd.concat(df_list, ignore_index=True)
        return df_full

    df = fetch_weather_full(lat, lon, start_date, end_date)
    st.subheader("Historical Weather Data")
    st.dataframe(df.head(10))
    st.write(f"Total rows fetched: {len(df)}")

    # -----------------------------
    # 4️⃣ Detect Extreme Events
    # -----------------------------
    extreme_temp = df[df["temperature_2m_max"] > 35]
    extreme_cold = df[df["temperature_2m_min"] < 0]
    extreme_rain = df[df["precipitation_sum"] > 50]

    st.subheader("Extreme Events")
    st.write(f"🔥 Heatwaves (>35°C): {len(extreme_temp)} days")
    st.write(f"❄ Cold Spells (<0°C): {len(extreme_cold)} days")
    st.write(f"🌧 Heavy Rain (>50mm): {len(extreme_rain)} days")

    # -----------------------------
    # 5️⃣ Plot Historical Temperature
    # -----------------------------
    fig_temp = px.line(df, x="time", y=["temperature_2m_max","temperature_2m_min"], 
                       labels={"value":"Temperature (°C)","time":"Date"},
                       title=f"Temperature Trend in {city}")
    st.plotly_chart(fig_temp, use_container_width=True)

    # -----------------------------
    # 6️⃣ Forecast Max Temperature
    # -----------------------------
    st.subheader("Forecast Max Temperature (Next 14 Days)")
    df_prophet = df[["time","temperature_2m_max"]].rename(columns={"time":"ds","temperature_2m_max":"y"})
    m = Prophet(daily_seasonality=True)
    m.fit(df_prophet)
    future = m.make_future_dataframe(periods=14)
    forecast = m.predict(future)

    # Highlight predicted heatwaves
    forecast["Extreme"] = forecast["yhat"] > 35

    fig_forecast = px.line(forecast, x="ds", y="yhat", title="Forecast Max Temperature")
    fig_forecast.add_scatter(x=forecast[forecast["Extreme"]]["ds"], 
                             y=forecast[forecast["Extreme"]]["yhat"], 
                             mode="markers", marker=dict(color="red", size=10), name="Predicted Heatwave")
    st.plotly_chart(fig_forecast, use_container_width=True)