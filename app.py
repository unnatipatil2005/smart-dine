from flask import Flask, render_template, request
import pandas as pd
import os
from models.classifier import classify_restaurant, analyze_cities
from models.recommender import get_recommendations

app = Flask(__name__)

# Ensure folders exist
os.makedirs("data", exist_ok=True)

# ===============================
# Homepage
# ===============================
@app.route('/')
def home():
    return render_template('index.html')


# ===============================
# Classifier Page
# ===============================
@app.route('/classify', methods=['GET', 'POST'])
def classify_page():
    data = pd.read_csv('E:\\downloads\\smart dine\\Dataset.csv')

    # Dropdown options
    cities = sorted(data['City'].dropna().unique().tolist())
    price_ranges = sorted(data['Price range'].dropna().unique().tolist())

    prediction = None

    if request.method == 'POST':
        city = request.form['city']
        avg_cost = float(request.form['avg_cost'])
        price = int(request.form['price'])

        # ✅ Correct argument order
        prediction = classify_restaurant(city, avg_cost, price)

    return render_template(
        'classify.html',
        cities=cities,
        price_ranges=price_ranges,
        prediction=prediction
    )


# ===============================
# Recommendation Page
# ===============================
@app.route('/recommend', methods=['GET', 'POST'])
def recommend_page():
    data = pd.read_csv('E:\\downloads\\smart dine\\Dataset.csv')

    cuisines = sorted(data['Cuisines'].dropna().unique().tolist())
    cities = sorted(data['City'].dropna().unique().tolist())
    prices = sorted(data['Price range'].dropna().unique().tolist())

    recommendations = None

    if request.method == 'POST':
        user_cuisine = request.form.get('cuisine', '').strip()
        user_price = int(request.form['price'])
        user_city = request.form['city']

        filtered = data.copy()

        # Apply filters safely
        if user_cuisine:
            filtered = filtered[filtered['Cuisines'].str.contains(user_cuisine, case=False, na=False)]

        filtered = filtered[
            (filtered['Price range'] == user_price) &
            (filtered['City'].str.contains(user_city, case=False, na=False))
        ]

        # If no match found
        if filtered.empty:
            recommendations = []
        else:
            recommendations = filtered[['Restaurant Name', 'Cuisines', 'Aggregate rating', 'Average Cost for two']].head(10)
            recommendations = recommendations.to_dict(orient='records')

    return render_template(
        'recommend.html',
        cuisines=cuisines,
        cities=cities,
        prices=prices,
        recommendations=recommendations
    )

# ===============================
# City Insights Page
# ===============================
@app.route('/insights')
def insights():
    city_data = analyze_cities()
    return render_template('insights.html', city_data=city_data.to_html(classes='table table-striped'))


# ===============================
# Run Flask
# ===============================
if __name__ == '__main__':
    app.run(debug=True)
