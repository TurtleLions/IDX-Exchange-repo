import pandas as pd
import numpy as np
import json
import joblib
from sklearn.cluster import KMeans

def haversine(lat1, lon1, lat2, lon2):
    R = 3959.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

coast_points = [
    (41.75, -124.20), (40.80, -124.16), (39.80, -123.83), (38.80, -123.65), 
    (37.80, -122.50), (36.80, -121.80), (35.80, -121.30), (34.80, -120.60), 
    (33.80, -118.40), (32.80, -117.26)
]

def min_dist_to_coast(lat, lon):
    distances = [haversine(lat, lon, c_lat, c_lon) for c_lat, c_lon in coast_points]
    return min(distances)

def prepare_data():
    train_df = pd.read_csv('data/engineered_train_v2.csv')
    
    y_train_log = np.log1p(train_df['ClosePrice'])

    kmeans = KMeans(n_clusters=200, random_state=42, n_init=10)
    train_df['Cluster'] = kmeans.fit_predict(train_df[['Latitude', 'Longitude']])

    cluster_means = y_train_log.groupby(train_df['Cluster']).mean()
    global_mean = y_train_log.mean()
    cluster_counts = train_df['Cluster'].value_counts()
    smoothing = 10
    smoothed_means = (cluster_counts * cluster_means + smoothing * global_mean) / (cluster_counts + smoothing)

    train_df['Cluster_encoded'] = train_df['Cluster'].map(smoothed_means).fillna(global_mean)
    train_df.drop(columns=['Cluster'], inplace=True)

    train_df['Dist_Coast'] = train_df.apply(lambda row: min_dist_to_coast(row['Latitude'], row['Longitude']), axis=1)

    train_df['LivingArea_Sq'] = train_df['LivingArea'] ** 2
    train_df['LotSize_Sq'] = train_df['LotSizeSquareFeet'] ** 2
    train_df['LivingArea_Cu'] = train_df['LivingArea'] ** 3

    cols_to_drop = ['GeoCluster', 'Lat_Lon_Product', 'Lat_Squared', 'Lon_Squared']
    for c in cols_to_drop:
        if c in train_df.columns:
            train_df.drop(columns=[c], inplace=True)
            
    X_train = train_df.drop(columns=['ClosePrice'])
    
    # Save feature names and medians
    medians = X_train.median().to_dict()
    
    # Also save the model's expected features to ensure order
    model = joblib.load('models/optuna_champion_ensemble.pkl')
    # StackingRegressor might have feature_names_in_ in newer scikit-learn
    if hasattr(model, 'feature_names_in_'):
        feature_names = list(model.feature_names_in_)
    else:
        # fallback to X_train columns
        feature_names = list(X_train.columns)
        
    output = {
        'features': feature_names,
        'medians': medians
    }
    
    with open('models/feature_defaults.json', 'w') as f:
        json.dump(output, f, indent=4)

    print("Saved feature defaults to models/feature_defaults.json")
    print(f"Number of features: {len(feature_names)}")

if __name__ == '__main__':
    prepare_data()
