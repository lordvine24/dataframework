# -------------------------------
# 📦 Import Libraries
# -------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# For Jupyter Notebooks only:
# %matplotlib inline

# -------------------------------
# 🧠 Task 1: Load and Explore the Dataset
# -------------------------------

try:
    # Load the Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    
    print("✅ Dataset loaded successfully.\n")

    # Display first few rows
    print("🔍 First 5 rows:")
    print(df.head())

    # Check data types
    print("\n🧱 Data Types:")
    print(df.dtypes)

    # Check for missing values
    print("\n❓ Missing Values:")
    print(df.isnull().sum())

    # Clean dataset (drop or fill missing values if any)
    df.dropna(inplace=True)
    print("\n🧹 Data cleaned (dropped missing values if any).")

except FileNotFoundError:
    print("❌ File not found. Please check the file path.")
except Exception as e:
    print(f"⚠️ An error occurred: {e}")

# -------------------------------
# 📊 Task 2: Basic Data Analysis
# -------------------------------

print("\n📈 Basic Statistical Summary:")
print(df.describe())

# Group by species and compute mean values
print("\n📊 Mean Values Grouped by Species:")
grouped_means = df.groupby('species').mean()
print(grouped_means)

# -------------------------------
# 📈 Task 3: Data Visualization
# -------------------------------

# Set style for all plots
sns.set(style="whitegrid")

# 1. Line Chart – Simulated Time Series for Sepal Length
df_time = df.copy()
df_time['day'] = pd.date_range(start='2022-01-01', periods=len(df))

plt.figure(figsize=(10, 5))
plt.plot(df_time['day'], df_time['sepal length (cm)'], color='blue')
plt.title("Sepal Length Over Time (Simulated)")
plt.xlabel("Date")
plt.ylabel("Sepal Length (cm)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 2. Bar Chart – Average Petal Length by Species
plt.figure(figsize=(8, 6))
sns.barplot(x='species', y='petal length (cm)', data=df, palette='pastel')
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram – Distribution of Sepal Width
plt.figure(figsize=(8, 6))
plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot – Sepal Length vs Petal Length
plt.figure(figsize=(8, 6))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()

# -------------------------------
# 🧾 Final Observations
# -------------------------------
print("\n🔎 Observations:")
print("- Setosa species has the smallest petal size and is well-separated from the others.")
print("- Virginica generally has the largest sepal and petal measurements.")
print("- Visualizations clearly highlight inter-species differences.")
print("- Line chart simulates time-series and may be replaced with real date data for real-world scenarios.")
