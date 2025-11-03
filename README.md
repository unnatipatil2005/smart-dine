# 🍽️ Restaurant Recommendation & Cuisine Classifier

A Flask-based web app that recommends restaurants based on user preferences (city, cuisine type, and price range) and classifies cuisines using a trained ML model.  
The app also provides data insights with interactive visualizations and a map to explore restaurant distribution.

---

## 🚀 Features

- 🏙️ **Restaurant Recommendation:** Get personalized restaurant suggestions based on city, cuisine, and price range.  
- 🤖 **Cuisine Classifier:** Predict cuisine type using restaurant attributes like city, cost, and price range.  
- 📊 **Insights Dashboard:** Explore restaurant trends, cost distribution, and popular cuisines.  
- 🗺️ **Interactive Map:** View restaurant locations directly on the insights page.  
- 💡 **Clean UI:** Warm color palette, consistent theme across all pages.

---

## 🧠 Tech Stack

| Component | Technology |
|------------|-------------|
| Backend | Flask (Python) |
| Frontend | HTML, CSS (Bootstrap 5), Jinja2 |
| Data | CSV Dataset (Restaurants) |
| ML Model | Logistic Regression / Random Forest (Scikit-learn) |
| Visualization | Plotly / Folium / Matplotlib |
| Deployment | Localhost / Render / PythonAnywhere |

---

## ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/restaurant-recommender.git
cd restaurant-recommender
2️⃣ Create a virtual environment (optional but recommended)
bash
Copy code
python -m venv venv
venv\Scripts\activate      # For Windows
source venv/bin/activate   # For macOS/Linux
3️⃣ Install dependencies
bash
Copy code
pip install -r requirements.txt
4️⃣ Run the Flask app
bash
Copy code
python app.py
5️⃣ Open in browser
Go to:
👉 http://127.0.0.1:5000/

🧩 Folder Structure
csharp
Copy code
restaurant-recommender/
│
├── app.py                     # Main Flask application
├── model.pkl                  # Trained ML model
├── data/
│   └── restaurants.csv         # Dataset file
├── static/
│   ├── style.css
│   └── images/
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── recommendations.html
│   ├── classifier.html
│   └── insights.html
├── requirements.txt
└── README.md
📚 Future Improvements
Add user authentication

Include reviews and sentiment-based recommendations

Add a voice assistant using ElevenLabs or Gemini API

Deploy on Render or AWS