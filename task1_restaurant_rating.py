import pandas as pd
df = pd.read_csv("Dataset.csv")
print("Dataset Loaded Successfully!")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())
df['Cuisines'] = df['Cuisines'].fillna(df['Cuisines'].mode()[0])
print("\nMissing values after cleaning:")
print(df.isnull().sum())
df.drop([
    'Restaurant ID',
    'Restaurant Name',
    'Address',
    'Locality',
    'Locality Verbose',
    'Rating color',
    'Rating text'
], axis=1, inplace=True)
print("\nRemaining Columns:")
print(df.columns)# Label Encoding
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col].astype(str))
print("\nData Encoded Successfully!")
# Features and Target
X = df.drop('Aggregate rating', axis=1)
y = df['Aggregate rating']
# Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
print("Train-Test Split Done!")
# Random Forest Model
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)
print("Model Training Complete!")
# Prediction
y_pred = model.predict(X_test)
# Evaluation
from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nModel Performance:")
print("MSE:", mse)
print("R2 Score:", r2)
# Feature Importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})
print("\nFeature Importance:")
print(importance.sort_values(by='Importance', ascending=False))