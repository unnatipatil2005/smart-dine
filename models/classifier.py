# models/classifier.py
import pandas as pd
import folium
import os
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

# ======================================================
# 1️⃣ CITY INSIGHT FUNCTION (already working)
# ======================================================
def analyze_cities(data_path='E:\\downloads\\smart dine\\Dataset.csv', save_csv=True, save_map=True):
    # Ensure folders exist
    os.makedirs('data', exist_ok=True)
    os.makedirs('static', exist_ok=True)

    data = pd.read_csv(data_path)

    # Handle missing values
    data['Latitude'] = data['Latitude'].fillna(data['Latitude'].mean())
    data['Longitude'] = data['Longitude'].fillna(data['Longitude'].mean())

    # =============================
    # Compute city-level statistics
    # =============================
    city_stats = data.groupby('City').agg({
        'Aggregate rating': 'mean',
        'Average Cost for two': 'mean',
        'Price range': 'mean'
    }).reset_index()

    city_stats.rename(columns={
        'Aggregate rating': 'Average Rating',
        'Average Cost for two': 'Average Cost',
        'Price range': 'Average Price Range'
    }, inplace=True)

    # =============================
    # Generate Folium map
    # =============================
    if save_map:
        map_center = [data['Latitude'].mean(), data['Longitude'].mean()]
        restaurant_map = folium.Map(location=map_center, zoom_start=5, tiles='CartoDB positron')

        for _, row in data.iterrows():
            folium.CircleMarker(
                location=[row['Latitude'], row['Longitude']],
                radius=4,
                color='darkred',
                fill=True,
                fill_opacity=0.7,
                popup=f"<b>{row['Restaurant Name']}</b><br>⭐ {row['Aggregate rating']}",
            ).add_to(restaurant_map)

        restaurant_map.save('static/restaurant_map.html')

    if save_csv:
        city_stats.to_csv('data/city_analysis.csv', index=False)

    return city_stats


# ======================================================
# 2️⃣ SIMPLE RESTAURANT CLASSIFICATION MODEL
# ======================================================

import os
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

def train_classifier(data_path='E:\\downloads\\smart dine\\Dataset.csv'):
    data = pd.read_csv(data_path)

    # Simplify: predict Cuisine Type based on Cost, Price Range, and City
    data = data[['Average Cost for two', 'Price range', 'City', 'Cuisines']].dropna()

    # Encode categorical
    le_city = LabelEncoder()
    le_cuisine = LabelEncoder()

    data['City_enc'] = le_city.fit_transform(data['City'])
    data['Cuisine_enc'] = le_cuisine.fit_transform(data['Cuisines'])

    X = data[['Average Cost for two', 'Price range', 'City_enc']]
    y = data['Cuisine_enc']

    # Use pipeline for scaling + fast solver
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver='saga',      # faster for large/multi-class data
            max_iter=300,       # limit iterations
            n_jobs=-1,          # use all CPU cores
            verbose=1           # print training progress
        )
    )

    model.fit(X, y)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/restaurant_classifier.pkl')
    joblib.dump(le_city, 'models/city_encoder.pkl')
    joblib.dump(le_cuisine, 'models/cuisine_encoder.pkl')

    return "✅ Classifier trained and saved successfully!"



def classify_restaurant(city, avg_cost, price_range):
    """
    Predicts cuisine type based on city, cost, and price range.
    """
    model_path = 'models/restaurant_classifier.pkl'
    city_enc_path = 'models/city_encoder.pkl'
    cuisine_enc_path = 'models/cuisine_encoder.pkl'

    if not all(os.path.exists(p) for p in [model_path, city_enc_path, cuisine_enc_path]):
        return "Model not found. Please train it first using train_classifier()."

    # Load model + encoders
    model = joblib.load(model_path)
    le_city = joblib.load(city_enc_path)
    le_cuisine = joblib.load(cuisine_enc_path)

    # Transform input
    try:
        city_encoded = le_city.transform([city])[0]
    except ValueError:
        return f"City '{city}' not recognized. Try a city from the training data."

    X_input = pd.DataFrame([[avg_cost, price_range, city_encoded]],
                           columns=['Average Cost for two', 'Price range', 'City_enc'])

    pred_enc = model.predict(X_input)[0]
    predicted_cuisine = le_cuisine.inverse_transform([pred_enc])[0]

    return f"Predicted cuisine type: {predicted_cuisine}"
