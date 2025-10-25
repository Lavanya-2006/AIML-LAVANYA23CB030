import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix



data = {
    'tweet': [
        'I love this product!',
        'This is amazing, very happy!',
        'Worst experience ever',
        'I hate it, very bad',
        'So good, highly recommend!',
        'Terrible, will not buy again',
        'Absolutely fantastic, loved it',
        'Really disappointing and poor service'
    ],
    'sentiment': [
        'positive',
        'positive',
        'negative',
        'negative',
        'positive',
        'negative',
        'positive',
        'negative'
    ]
}

df = pd.DataFrame(data)


vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['tweet']).toarray()

le = LabelEncoder()
y = le.fit_transform(df['sentiment'])  # 1=positive, 0=negative


x_train, x_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, df, test_size=0.25, random_state=42, stratify=y
)


sgd_model = SGDClassifier(loss='log_loss', max_iter=1000, random_state=42)
sgd_model.fit(x_train, y_train)


y_pred = sgd_model.predict(x_test)


print("\n--- Tweet Sentiment Prediction ---")
for tweet, actual, pred in zip(df_test['tweet'], y_test, y_pred):
    print(f"Tweet: {tweet}")
    print(f"Actual Sentiment: {le.inverse_transform([actual])[0]}")
    print(f"Predicted Sentiment: {le.inverse_transform([pred])[0]}")
    print("-------------------------------")