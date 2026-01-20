import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Set style
sns.set(style="whitegrid")

# Load data
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
train_path = os.path.join(DATA_DIR, 'train.csv')

if not os.path.exists(train_path):
    print(f"Error: {train_path} not found.")
    exit(1)

df = pd.read_csv(train_path)

# 1. Inspect Data structure
print("--- Head ---")
print(df.head())
print("\n--- Info ---")
print(df.info())
print("\n--- Describe ---")
print(df.describe())
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 2. Visualizations
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Survival Count
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.savefig(os.path.join(OUTPUT_DIR, 'survival_count.png'))
plt.close()

# Survival by Sex
plt.figure(figsize=(6, 4))
sns.barplot(x='Sex', y='Survived', data=df)
plt.title('Survival Rate by Sex')
plt.savefig(os.path.join(OUTPUT_DIR, 'survival_by_sex.png'))
plt.close()

# Survival by Pclass
plt.figure(figsize=(6, 4))
sns.barplot(x='Pclass', y='Survived', data=df)
plt.title('Survival Rate by Class')
plt.savefig(os.path.join(OUTPUT_DIR, 'survival_by_pclass.png'))
plt.close()

# Age Distribution by Survival
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Age', hue='Survived', kde=True, element="step")
plt.title('Age Distribution by Survival')
plt.savefig(os.path.join(OUTPUT_DIR, 'age_distribution_survival.png'))
plt.close()

# Correlation Heatmap
plt.figure(figsize=(10, 8))
numeric_df = df.select_dtypes(include=['float64', 'int64'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.png'))
plt.close()

print(f"\nPlots saved to {OUTPUT_DIR}")
