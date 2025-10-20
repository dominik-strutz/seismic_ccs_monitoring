import pickle
import pandas as pd


LON_MIN, LON_MAX = -2.0, 2.0
LAT_MIN, LAT_MAX = 52.0, 56.0

landmarks      = pd.read_csv(
    'data/geographic_data/landmarks.csv')
endurance_data = pd.read_csv(
    'data/geographic_data/endurance_data.csv')
hornsea_4_data   = pd.read_csv(
    'data/geographic_data/hornsea_4_data.csv')
seismic_stations = pd.read_csv(
    'data/geographic_data/seismic_stations_three_component.csv')

# load pickled NYMA_array from file
with open('data/geographic_data/NYMA_array.pkl', 'rb') as f:
    NYMA_array = pickle.load(f)
    
boulby_data = pd.read_csv(
    'data/geographic_data/boulby_data.csv')