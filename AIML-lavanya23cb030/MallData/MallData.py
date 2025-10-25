import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# --- Sample Tweet Dataset ---
data = {
    'tweet': [
        'I love this product, it’s amazing!',
        'What a terrible experience, I hated it.',
        'Absolutely fantastic, highly recommend!',
        'Worst purchase ever, very disappointed.',
        'Great service and friendly staff.',
        'The food was cold and tasteless.',
        'Wonderful experience, will come again!',
        'Bad quality and poor support.',
        'Amazing quality, worth every penny!',
        'Not satisfied at all, waste of money.'
    ],
    'sentiment': [
        'positive', 'negative', 'positive', 'negative', 'positive',
        'negative', 'positive', 'negative', 'positive', 'negative'
    ]
}

df = pd.DataFrame(data)

# --- Step 1: Vectorize Text Data ---
vectorizer = CountVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['tweet']).toarray()

# --- Step 2: Apply K-Means Clustering ---
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X)

# --- Step 3: Encode Actual Sentiments for Comparison ---
le = LabelEncoder()
y_true = le.fit_transform(df['sentiment'])  # positive=1, negative=0

accuracy = max(
    accuracy_score(y_true, df['cluster']),
    accuracy_score(y_true, 1 - df['cluster'])
)

print("\n--- K-Means Clustering Results ---")
print(df[['tweet', 'sentiment', 'cluster']])
print(f"\nClustering Accuracy (approx.): {accuracy * 100:.2f}%")

cm = confusion_matrix(y_true, df['cluster'])
print("\nConfusion Matrix:\n", cm)


plt.figure(figsize=(6, 4))
plt.hist(df['cluster'], bins=2, color='skyblue', rwidth=0.8)
plt.title('K-Means Cluster Distribution')
plt.xlabel('Cluster Label')
plt.ylabel('Number of Tweets')
plt.show()