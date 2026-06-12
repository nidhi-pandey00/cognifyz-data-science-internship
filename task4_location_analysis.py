import pandas as pd
import matplotlib.pyplot as plt
# Load Dataset
df = pd.read_csv("Dataset.csv")
print("Dataset Loaded Successfully!")
# Handle Missing Values
df['Cuisines'] = df['Cuisines'].fillna("Unknown")
# Top Cities by Restaurant Count
city_count = df['City'].value_counts()
print("\nTop 10 Cities with Most Restaurants:")
print(city_count.head(10))
# Average Rating by City
avg_rating = df.groupby('City')['Aggregate rating'].mean()
print("\nTop 10 Cities by Average Rating:")
print(avg_rating.sort_values(ascending=False).head(10))
# Average Price Range by City
avg_price = df.groupby('City')['Price range'].mean()
print("\nTop 10 Cities by Average Price Range:")
print(avg_price.sort_values(ascending=False).head(10))
# Most Popular Cuisine by City
popular_cuisine = df.groupby('City')['Cuisines'].agg(
    lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown"
)
print("\nMost Popular Cuisine in Each City:")
print(popular_cuisine.head(10))
# Latitude & Longitude Statistics
print("\nLocation Statistics:")
print(df[['Latitude', 'Longitude']].describe())
# Map Visualization
plt.figure(figsize=(10, 6))
plt.scatter(df['Longitude'], df['Latitude'])
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Restaurant Locations Distribution")
plt.show()