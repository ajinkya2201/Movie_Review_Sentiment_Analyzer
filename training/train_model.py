from pathlib import Path
import pandas as pd
import re
import string
from bs4 import BeautifulSoup
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import  TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)
import joblib


stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

vectorizer = TfidfVectorizer(max_features=5000)



def  clean_text(text):
    text = text.lower()   #convert tp lowercase
    text = BeautifulSoup(text, "html.parser").get_text()  #remove HTML tags
    text = text.translate(str.maketrans("", "", string.punctuation))  #remove punctuations
    text = re.sub(r"\d+", "", text)  # remove numbers 
    text = re.sub(r"\s+", " ", text).strip() # remove extra space
    text = re.sub(r"[^a-zA-Z\s]", "", text) #remove non alphabetic characters 
    
    return text 

def tokenize_text(text):
    return word_tokenize(text)
    

train_path = Path("../datasets/aclImdb/train")


reviews = []
sentiments = []

# Read Positive Reviews
for file in (train_path / "pos").glob("*.txt"):
    with open(file, "r", encoding="utf-8") as f:
        reviews.append(f.read())
        sentiments.append("Positive")

# Read Negative Reviews
for file in (train_path / "neg").glob("*.txt"):
    with open(file, "r", encoding="utf-8") as f:
        reviews.append(f.read())
        sentiments.append("Negative")

# Create DataFrame
df = pd.DataFrame({
    "review": reviews,
    "sentiment": sentiments
})

df["clean_review"] = df["review"].apply(clean_text)
df["tokens"] = df["clean_review"].apply(tokenize_text)

df["filtered_tokens"] = df["tokens"].apply(
    lambda tokens: [word for word in tokens if word not in stop_words]
)

df["lemmatized_tokens"] = df["filtered_tokens"].apply(
    lambda tokens: [lemmatizer.lemmatize(word) for word in tokens]
)

df["processed_review"] = df["lemmatized_tokens"].apply(
    lambda tokens: " ".join(tokens)
)

X = vectorizer.fit_transform(df["processed_review"])
y = df["sentiment"].map({"Positive": 1,"Negative": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

joblib.dump(model, "../models/sentiment_model.pkl")
joblib.dump(vectorizer, "../models/tfidf_vectorizer.pkl")
print("\nModel and TF-IDF Vectorizer saved successfully!")

