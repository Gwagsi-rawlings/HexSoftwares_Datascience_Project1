import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml

# Set style for better visualizations
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = [12, 8]

# Download and load the Titanic dataset
print("Loading Titanic dataset...")
df = fetch_openml(name='titanic', version=1, as_frame=True, parser='auto').frame

# Display basic information about the dataset
print("\nFirst few rows of the dataset:")
print(df.head())
print("\nDataset information:")
print(df.info())

# Display missing values analysis
print("\nMissing values analysis:")
missing_values = df.isnull().sum()
missing_percentages = (missing_values / len(df) * 100).round(2)
missing_data = pd.DataFrame({
    'Missing Values': missing_values,
    'Percentage': missing_percentages
})
print(missing_data[missing_data['Missing Values'] > 0])

# Data preprocessing and cleaning
print("\nCleaning the dataset...")

# Convert datatypes
df['survived'] = df['survived'].astype(int)
df['sex'] = df['sex'].astype('category')
df['embarked'] = df['embarked'].astype('category')
df['pclass'] = df['pclass'].astype(int)

# Handle missing values
print("\nHandling missing values...")
# Age: Fill with median by passenger class
for pclass in df['pclass'].unique():
    mask = (df['pclass'] == pclass) & (df['age'].isna())
    df.loc[mask, 'age'] = df[df['pclass'] == pclass]['age'].median()

# Embarked: Fill with mode
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# Fare: Fill with median by passenger class
df['fare'] = df.groupby('pclass')['fare'].transform(lambda x: x.fillna(x.median()))

# Remove duplicates
df_clean = df.drop_duplicates().reset_index(drop=True)

# Basic statistical analysis
print("\nBasic Statistical Analysis:")
print("\nNumerical Variables Summary:")
print(df_clean[['age', 'fare', 'sibsp', 'parch']].describe())

print("\nSurvival Rate Analysis:")
survival_stats = df_clean.groupby(['pclass', 'sex'])['survived'].agg(['count', 'mean']).round(3)
print(survival_stats)

# Calculate correlations for numerical variables
numeric_cols = ['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']
correlations = df_clean[numeric_cols].corr()

# Save the cleaned dataset
print("\nSaving cleaned dataset...")
df_clean.to_csv('titanic_dataset_clean_final.csv', index=False)
print("Dataset saved to 'titanic_dataset_clean_final.csv'")

# Create comprehensive visualizations
print("\nCreating visualizations...")

# 1. Survival Distribution by Class and Sex
plt.figure(figsize=(12, 6))
sns.barplot(data=df_clean, x='pclass', y='survived', hue='sex')
plt.title('Survival Rate by Class and Sex')
plt.xlabel('Passenger Class')
plt.ylabel('Survival Rate')
plt.savefig('survival_by_class_sex.png')
plt.close()

# 2. Age Distribution by Survival
plt.figure(figsize=(12, 6))
sns.kdeplot(data=df_clean, x='age', hue='survived', multiple="stack")
plt.title('Age Distribution by Survival Status')
plt.xlabel('Age')
plt.ylabel('Density')
plt.savefig('age_survival_distribution.png')
plt.close()

# 3. Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlations, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix of Numerical Variables')
plt.savefig('correlation_heatmap.png')
plt.close()

# 4. Fare Distribution by Class
plt.figure(figsize=(12, 6))
sns.boxplot(data=df_clean, x='pclass', y='fare')
plt.title('Fare Distribution by Passenger Class')
plt.xlabel('Passenger Class')
plt.ylabel('Fare')
plt.savefig('fare_by_class.png')
plt.close()

# 5. Family Size Analysis
df_clean['family_size'] = df_clean['sibsp'] + df_clean['parch'] + 1
plt.figure(figsize=(12, 6))
sns.barplot(data=df_clean, x='family_size', y='survived')
plt.title('Survival Rate by Family Size')
plt.xlabel('Family Size')
plt.ylabel('Survival Rate')
plt.savefig('survival_by_family_size.png')
plt.close()

print("\nAnalysis Summary:")
print("1. Created visualizations showing:")
print("   - Survival rates by class and sex")
print("   - Age distribution by survival status")
print("   - Correlation heatmap of numerical variables")
print("   - Fare distribution by passenger class")
print("   - Survival rate by family size")
print("\nAll visualizations have been saved as PNG files.")
print("\nKey Findings:")
print(f"- Overall survival rate: {(df_clean['survived'].mean()*100):.1f}%")
print(f"- Average age: {df_clean['age'].mean():.1f} years")
print(f"- Most common passenger class: {df_clean['pclass'].mode()[0]}")
print(f"- Average fare: ${df_clean['fare'].mean():.2f}")
