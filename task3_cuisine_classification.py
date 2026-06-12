import pandas as pd
# Load Dataset
df = pd.read_csv("Dataset.csv")
print("Dataset Loaded Successfully!")
# Handle Missing Values
df['Cuisines'] = df['Cuisines'].fillna(df['Cuisines'].mode()[0])
# Select Features
df = df[[
    'Country Code',
    'City',
    'Average Cost for two',
    'Price range',
    'Votes',
    'Aggregate rating',
    'Cuisines'
]]
# Keep Top 10 Most Common Cuisines
top_cuisines = df['Cuisines'].value_counts().head(10).index
df = df[df['Cuisines'].isin(top_cuisines)]
# Encode Categorical Variables
from sklearn.preprocessing import LabelEncoder
le_city = LabelEncoder()
df['City'] = le_city.fit_transform(df['City'])
le_cuisine = LabelEncoder()
df['Cuisines'] = le_cuisine.fit_transform(df['Cuisines'])
# Features and Target
X = df.drop('Cuisines', axis=1)
y = df['Cuisines']
# Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)
print("Model Training Complete!")
# Prediction
y_pred = model.predict(X_test)
# Evaluation
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))