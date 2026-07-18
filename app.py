from flask import Flask,render_template,request
import joblib
from utils.preprocessing import preprocess_text
from models import db, Review
from sqlalchemy import func
import os 

app = Flask(__name__)

app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:Ajinkya%4022@localhost/movie_sentiment_db"
)

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")



@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict",methods=["POST"])
def predict():
    movie_name = request.form["movie_name"]
    review = request.form["review"]
    
    processed_review = preprocess_text(review)
    review_vector = vectorizer.transform([processed_review])
    
    prediction = model.predict(review_vector)[0]
    probabilities = model.predict_proba(review_vector)
    
    confidence = float(round(max(probabilities[0]) * 100, 2))     
      
    if prediction == 1:
        sentiment = "Positive"
        
    else:
        sentiment = "Negative"
        
    print("Prediction:", prediction)
    print("Sentiment:", sentiment)
    print("Confidence:", confidence) 
    print(type(confidence))
        
    new_review = Review(
        movie_name = movie_name,
        review = review,
        sentiment = sentiment,
        confidence = confidence
    )
    
    db.session.add(new_review)
    db.session.commit()
        
    
    return render_template("result.html",review = review,sentiment = sentiment,
                           confidence = confidence,movie_name = movie_name)
    
    
@app.route("/history")
def history():
        reviews = Review.query.order_by(Review.created_at.desc()).all()
        return render_template("history.html",reviews = reviews)
    
    
from sqlalchemy import func

@app.route("/dashboard")
def dashboard():

    total_reviews = Review.query.count()

    positive_reviews = Review.query.filter_by(
        sentiment="Positive"
    ).count()

    negative_reviews = Review.query.filter_by(
        sentiment="Negative"
    ).count()

    average_confidence = db.session.query(
        func.avg(Review.confidence)
    ).scalar()

    top_movies = (
        db.session.query(
            Review.movie_name,
            func.count(Review.id).label("count")
        )
        .group_by(Review.movie_name)
        .order_by(func.count(Review.id).desc())
        .limit(5)
        .all()
    )

    return render_template(
        "dashboard.html",
        total_reviews=total_reviews,
        positive_reviews=positive_reviews,
        negative_reviews=negative_reviews,
        average_confidence=round(average_confidence or 0, 2),
        top_movies=top_movies
    )




with app.app_context():
    db.create_all()
    
    
if __name__ == "__main__":
    app.run(debug=True)