
import streamlit as st
import joblib
import pandas as pd

project_path = "/content/drive/MyDrive/Colab Notebooks/Predictive_Maintenance_System"
model_path = project_path + "/models"
# Load the saved files
model = joblib.load(f'{model_path}/lgbm_predictive_maintenance.pkl')
feature_columns = joblib.load(f'{model_path}/feature_columns.pkl')

def preprocess(df):
  selected_sensors = ['sensor2','sensor3','sensor4','sensor7','sensor8','sensor9','sensor11','sensor12','sensor13','sensor14','sensor15',
                      'sensor17','sensor20','sensor21']

  # Moving averages
  for sensor in selected_sensors:
    df[sensor+'moving_avg'] = (df.groupby('engine_id')[sensor].transform(lambda x: x.rolling(window=5,min_periods=1).mean()))

  # Lag features (RAW sensor values)
  for sensor in selected_sensors:
    df[sensor+'_lag1'] = (df.groupby('engine_id')[sensor].shift(1))

  # Trend features (RAW sensor values)
  for sensor in selected_sensors:
    df[sensor+'_diff'] = (df[sensor] - df[sensor+'_lag1'])

  df.fillna(0,inplace=True)

  return df

st.title("Predictive Maintenance System")
# File uploader widget
uploaded_file = st.file_uploader("Upload sensor file",type=["csv","txt"])

# Process the file
if uploaded_file:
  data = pd.read_csv(uploaded_file,sep=r"\s+",header=None)
  columns = ['engine_id','cycle','setting1','setting2','setting3'] + \
          [f'sensor{i}' for i in range(1,22)]

  data.columns = columns
  data = preprocess(data)

  # Get last cycle of each engine
  last_cycle_idx = (data.groupby('engine_id')['cycle'].idxmax())

  latest_data = data.loc[last_cycle_idx]
  # training columns = feature columns
  latest_data = latest_data[feature_columns]

  # Predict
  prediction = model.predict(latest_data)

  results = pd.DataFrame({'Engine_ID':data.loc[last_cycle_idx,'engine_id'].values,
                          'Predicted_RUL':prediction})

  # Calculate Health Score
  MAX_RUL = 361   # from train RUL max
  results['Health_Score'] = (results['Predicted_RUL']/MAX_RUL)*100
  results['Health_Score'] = (results['Health_Score'].clip(upper=100))

  # Status
  def status(score):
    if score>80:
      return "Healthy"
    elif score>50:
      return "Needs Attention"
    else:
      return "Critical"

  results['Status'] = (results['Health_Score'].apply(status))

  st.subheader("Engine Health Report")
  # Display
  st.dataframe(results)

else:
    st.info(
        "Please upload a sensor file"
    )
