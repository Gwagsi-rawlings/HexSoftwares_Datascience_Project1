import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml

# Set style for better visualizations
plt.style.use('seaborn')
sns.set_palette("husl")

# Download the Titanic dataset
print("Downloading Titanic dataset...")
try:
    df = fetch_openml(name='titanic', version=1, as_frame=True, parser='auto').frame
    # Save the dataset locally for future use
    df.to_csv('titanic_dataset.csv', index=False)
    print("Dataset downloaded and saved successfully!")
except Exception as e:
    print("Trying to load from local file...")
    try:
        df = pd.read_csv('titanic_dataset.csv')
        print("Dataset loaded from local file successfully!")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise

# Convert survived to numeric and create a more readable label
df['survived'] = df['survived'].astype(int)
df['survival_label'] = df['survived'].map({0: 'Did not survive', 1: 'Survived'})

# Display the first few rows of the dataset
print("\nFirst few rows of the dataset:")
print(df.head())

# Display dataset information
print("\nDataset information:")
print(df.info())

# Display statistical summary
print("\nStatistical summary:")
print(df.describe())

# Display dataset dimensions
print("\nDataset shape (rows, columns):")
print(df.shape)

# Display column names
print("\nColumn names:")
print(df.columns)

# Create visualizations
print("\nGenerating visualizations...")

# 1. Survival Distribution
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='survival_label')
plt.title('Survival Distribution in Titanic Dataset')
plt.xlabel('Survival Status')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.savefig('survival_distribution.png')
plt.close()

# 2. Age Distribution by Survival
plt.figure(figsize=(12, 6))
sns.histplot(data=df, x='age', hue='survival_label', multiple="stack", bins=30)
plt.title('Age Distribution by Survival Status')
plt.xlabel('Age')
plt.ylabel('Count')
plt.savefig('age_distribution.png')
plt.close()

# 3. Survival by Passenger Class
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='pclass', hue='survival_label')
plt.title('Survival by Passenger Class')
plt.xlabel('Passenger Class')
plt.ylabel('Count')
plt.savefig('survival_by_class.png')
plt.close()

# 4. Survival Rate by Sex
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='sex', y='survived')
plt.title('Survival Rate by Sex')
plt.xlabel('Sex')
plt.ylabel('Survival Rate')
plt.savefig('survival_by_sex.png')
plt.close()

print("\nVisualizations have been saved as PNG files in your working directory.")
print("\nDataset Summary:")
print(f"Total passengers: {len(df)}")
print(f"Survival rate: {(df['survived'].mean() * 100):.2f}%")
print(f"Average age: {df['age'].mean():.1f} years")
print(f"\nSurvival rates by class:")
print(df.groupby('pclass')['survived'].mean().multiply(100).round(1).to_string())
