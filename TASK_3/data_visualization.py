import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

def clean_data(df):
    # Remove currency symbol and commas from Price and convert to float
    df['Price'] = df['Price'].str.replace('₹', '', regex=False).str.replace(',', '', regex=False)
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')

    # Convert Rating to numeric, coerce errors to NaN
    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')

    # Extract Brand from Name (first word)
    df['Brand'] = df['Name'].apply(lambda x: x.split()[0])

    return df

def visualize_data(df):
    sns.set(style="whitegrid")

    # Correlation heatmap for numerical features
    plt.figure(figsize=(8,6))
    corr = df[['Price', 'Rating']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig('TASK_3/correlation_heatmap.png')
    plt.close()

    # Pairplot for Price and Rating
    sns.pairplot(df[['Price', 'Rating']].dropna())
    plt.savefig('TASK_3/pairplot_price_rating.png')
    plt.close()

    # Bar chart for average price by top 10 brands
    plt.figure(figsize=(12,8))
    top_brands = df['Brand'].value_counts().nlargest(10).index
    avg_price = df[df['Brand'].isin(top_brands)].groupby('Brand')['Price'].mean().sort_values(ascending=False)
    sns.barplot(x=avg_price.index, y=avg_price.values, palette='viridis')
    plt.title('Average Price by Top 10 Brands')
    plt.xlabel('Brand')
    plt.ylabel('Average Price (₹)')
    plt.xticks(rotation=45)
    plt.savefig('TASK_3/avg_price_by_brand.png')
    plt.close()

    # Boxplot for ratings by brand (top 10 brands)
    plt.figure(figsize=(12,8))
    sns.boxplot(x='Brand', y='Rating', data=df[df['Brand'].isin(top_brands)])
    plt.title('Rating Distribution by Top 10 Brands')
    plt.xlabel('Brand')
    plt.ylabel('Rating')
    plt.xticks(rotation=45)
    plt.savefig('TASK_3/rating_by_brand.png')
    plt.close()

    # Scatterplot with regression line for Price vs Rating
    plt.figure(figsize=(10,6))
    sns.regplot(x='Price', y='Rating', data=df, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
    plt.title('Price vs Rating with Regression Line')
    plt.xlabel('Price (₹)')
    plt.ylabel('Rating')
    plt.savefig('TASK_3/price_vs_rating_regression.png')
    plt.close()

def main():
    filepath = 'TASK_1/scraped_laptops.csv'
    df = load_data(filepath)
    df = clean_data(df)
    visualize_data(df)
    print("Data visualization completed. Plots saved in TASK_3 folder.")

if __name__ == "__main__":
    main()
