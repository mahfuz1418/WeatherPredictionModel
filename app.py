from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
FEATURES = ['MinTemp', 'MaxTemp', 'Rainfall', 'Humidity9am', 'Humidity3pm',
            'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm', 'Pressure9am', 'Pressure3pm']

# Example days for a quick demo (same order as FEATURES)
SUNNY = [14.0, 28.0, 0.0, 50, 30, 33, 11, 17, 1021.0, 1018.0]
RAINY = [18.0, 24.0, 5.0, 85, 90, 55, 20, 28, 1006.0, 1003.0]
DEFAULT = [12.0, 23.0, 0.0, 70, 50, 40, 14, 19, 1017.0, 1015.0]

st.set_page_config(page_title='Weather Prediction', page_icon='🌦️', layout='centered')
st.markdown("""
<style>
.block-container {max-width: 820px; padding-top: 2.5rem;}
.hero {background: linear-gradient(135deg, #1e3a8a, #2563eb); border-radius: 16px;
       padding: 28px 32px; margin-bottom: 12px;}
.hero h1 {color: #fff; font-size: 1.8rem; margin: 0; padding: 0;}
.hero p {color: #dbeafe; margin: 6px 0 0;}
[data-testid="stForm"] {background: #fff; border-radius: 16px; padding: 24px;}
.result {border-radius: 16px; padding: 24px; text-align: center; margin-top: 8px; border: 1px solid;}
.result .icon {font-size: 3rem; line-height: 1.2;}
.result .title {font-size: 1.5rem; font-weight: 700;}
.rain {background: #eff6ff; border-color: #93c5fd; color: #1e3a8a;}
.dry  {background: #fffbeb; border-color: #fcd34d; color: #78350f;}
.bar {background: #fff; border-radius: 99px; height: 10px; margin: 14px auto 6px; max-width: 360px; overflow: hidden;}
.bar div {height: 100%; background: currentColor;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    saved = HERE / 'rain_model.joblib'
    if saved.exists():                      # use your saved model if it is there
        bundle = joblib.load(saved)
        return bundle['model'], bundle['features']
    df = pd.read_csv(HERE / 'weatherAUS.csv').dropna(subset=['RainTomorrow'])
    model = Pipeline([('imputer', SimpleImputer(strategy='median')),
                      ('tree', DecisionTreeClassifier(max_depth=12, min_samples_leaf=100, random_state=42))])
    y = (df['RainTomorrow'] == 'Yes').astype(int)
    # same 80% training split as the notebook, so both give the same results
    X_train, _, y_train, _ = train_test_split(df[FEATURES], y, test_size=0.2, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    return model, FEATURES


def fill(values):
    for name, value in zip(FEATURES, values):
        st.session_state[name] = value


model, features = load_model()
if FEATURES[0] not in st.session_state:
    fill(DEFAULT)

st.markdown('<div class="hero"><h1>🌦️ Weather Condition Prediction</h1>'
            "<p>Enter today's weather to find out if it will rain tomorrow.</p></div>",
            unsafe_allow_html=True)

c1, c2, _ = st.columns([1, 1, 2])
c1.button('☀️ Sunny example', on_click=fill, args=(SUNNY,), width='stretch')
c2.button('🌧️ Rainy example', on_click=fill, args=(RAINY,), width='stretch')

with st.form('weather'):
    st.markdown('##### 🌡️ Temperature and rain')
    a, b, c = st.columns(3)
    a.slider('Min temp (°C)', -10.0, 40.0, step=0.5, key='MinTemp')
    b.slider('Max temp (°C)', -5.0, 50.0, step=0.5, key='MaxTemp')
    c.slider('Rainfall today (mm)', 0.0, 150.0, step=0.5, key='Rainfall')

    st.markdown('##### 💧 Humidity')
    a, b = st.columns(2)
    a.slider('9 am (%)', 0, 100, key='Humidity9am')
    b.slider('3 pm (%)', 0, 100, key='Humidity3pm')

    st.markdown('##### 💨 Wind (km/h)')
    a, b, c = st.columns(3)
    a.slider('Strongest gust', 0, 140, key='WindGustSpeed')
    b.slider('Speed 9 am', 0, 130, key='WindSpeed9am')
    c.slider('Speed 3 pm', 0, 90, key='WindSpeed3pm')

    st.markdown('##### 🧭 Air pressure (hPa)')
    a, b = st.columns(2)
    a.slider('Pressure 9 am', 970.0, 1045.0, step=1.0, key='Pressure9am')
    b.slider('Pressure 3 pm', 970.0, 1045.0, step=1.0, key='Pressure3pm')

    submitted = st.form_submit_button('Predict', type='primary', width='stretch')

if submitted:
    if st.session_state['MinTemp'] > st.session_state['MaxTemp']:
        st.error('Min temperature cannot be higher than max temperature.')
    else:
        x = pd.DataFrame([{name: st.session_state[name] for name in FEATURES}])[features]
        chance = model.predict_proba(x)[0, 1]
        css, icon, title = (('rain', '🌧️', 'Rain expected tomorrow') if model.predict(x)[0] == 1
                            else ('dry', '☀️', 'No rain expected tomorrow'))
        st.markdown(f'<div class="result {css}"><div class="icon">{icon}</div>'
                    f'<div class="title">{title}</div>'
                    f'<div class="bar"><div style="width:{chance:.0%}"></div></div>'
                    f'<div>Chance of rain: <b>{chance:.0%}</b></div></div>',
                    unsafe_allow_html=True)

st.caption('Decision Tree model trained on Australian weather data (weatherAUS).')
