import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

# Load dataset
df = pd.read_csv("dataset/career_data.csv")

# Clean input
def clean(text):
    text = text.lower()
    text = text.replace("ml", "machine learning")
    text = text.replace("ai", "artificial intelligence")
    return text

df["Input"] = (df["Skills"] + " " + df["Interest"]).apply(clean)

X = df["Input"]
y = df["Career"]

# Better vectorization
cv = TfidfVectorizer(ngram_range=(1,3), min_df=2)

X_vec = cv.fit_transform(X)

# Better model
model = LinearSVC()
model.fit(X_vec, y)

print("Model trained successfully 🚀")