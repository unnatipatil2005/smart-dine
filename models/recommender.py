# models/recommender.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def get_recommendations(user_cuisine=None, user_price=None, user_city=None,
                        data_path='E:\\downloads\\smart dine\\Dataset.csv', n=5):
    # Load data
    data = pd.read_csv(data_path)
    data = data[['Restaurant Name', 'Cuisines', 'City', 'Aggregate rating', 'Average Cost for two', 'Price range']]
    data = data.dropna(subset=['Cuisines', 'City'])
    data['Cuisines'] = data['Cuisines'].astype(str)
    data['City'] = data['City'].astype(str)

    # ✅ Step 1: Flexible Filtering
    filtered = data.copy()

    if user_city:
        filtered = filtered[filtered['City'].str.contains(user_city, case=False, na=False)]

    if user_price is not None:
        filtered = filtered[filtered['Price range'] == user_price]

    if user_cuisine:  # no dropdown → user enters manually
        filtered = filtered[filtered['Cuisines'].str.contains(user_cuisine, case=False, na=False)]

    # If nothing found, return early
    if filtered.empty:
        return []

    # ✅ Step 2: Compute similarity based on combined features
    filtered['Combined_Features'] = (
        filtered['Cuisines'] + ' ' +
        filtered['City'] + ' ' +
        filtered['Average Cost for two'].astype(str)
    )

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(filtered['Combined_Features'])

    cosine_sim = cosine_similarity(tfidf_matrix)

    # ✅ Step 3: Rank top restaurants by similarity and rating
    avg_sim = cosine_sim.mean(axis=0)
    filtered['Similarity_Score'] = avg_sim

    # Weighted score = similarity * rating
    filtered['Final_Score'] = (
        0.7 * filtered['Similarity_Score'] + 0.3 * filtered['Aggregate rating']
    )

    top_recommendations = (
        filtered.sort_values(by='Final_Score', ascending=False)
        .head(n)
        [['Restaurant Name', 'Cuisines', 'City', 'Aggregate rating', 'Average Cost for two']]
    )

    # ✅ Step 4: Convert to dict for HTML rendering
    return top_recommendations.to_dict(orient='records')
