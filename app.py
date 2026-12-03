import streamlit as st

st.set_page_config(page_title="Landslide AI", page_icon="🌍")

st.title("🌍 Landslide Early Warning System")
st.write("AI-based monitoring prototype")

rain = st.slider("Rainfall (mm)", 0, 200, 40)
soil = st.slider("Soil Moisture (%)", 0, 100, 50)
slope = st.slider("Slope Instability (%)", 0, 100, 30)

if rain >= 100 or soil >= 80 or slope >= 75:
    st.error("HIGH RISK")
elif rain >= 50 or soil >= 60 or slope >= 50:
    st.warning("MEDIUM RISK")
else:
    st.success("LOW RISK")

st.caption("Educational demo only — not a real emergency warning system.")
