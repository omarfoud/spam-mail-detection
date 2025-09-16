import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv('mail_data.csv')

# Encode target labels (ham=1, spam=0)
df.loc[df['Category'] == 'ham', 'Category'] = 1
df.loc[df['Category'] == 'spam', 'Category'] = 0

# Features and labels
X = df["Message"]
y = df["Category"]


# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)

# Convert text data into TF-IDF features
vectorizer = TfidfVectorizer(min_df=1,stop_words='english',lowercase=True)
X_train=vectorizer.fit_transform(X_train)
X_test=vectorizer.transform(X_test)

y_test=y_test.astype('int')
y_train=y_train.astype('int')

# Train logistic regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))
