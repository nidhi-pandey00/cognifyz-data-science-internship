import pandas as pd
# Load Dataset
df = pd.read_csv("Dataset.csv")
print("Dataset Loaded Successfully!")
# Handle Missing Values
df['Cuisines'] = df['Cuisines'].fillna(df['Cuisines'].mode()[0])
# Select Important Columns
df = df[['Restaurant Name', 'Cuisines',
         'Average Cost for two',
         'Price range',
         'Aggregate rating']]
print(df.head())
def recommend_restaurants(cuisine, price_range):
    recommendations = df[
        (df['Cuisines'].str.contains(cuisine, case=False, na=False)) &
        (df['Price range'] == price_range)
    ]
    recommendations = recommendations.sort_values(
        by='Aggregate rating',
        ascending=False
    )
    return recommendations.head(5)
user_cuisine = "North Indian"
user_price_range = 2
result = recommend_restaurants(
    user_cuisine,
    user_price_range
)
print("\nRecommended Restaurants:")
print(result)