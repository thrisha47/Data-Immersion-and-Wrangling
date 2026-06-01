import pandas as pd
import numpy as np
data = {
    'Customer_ID': [101, 102, 103, 104, 105, 105],
    'Name': ['Ravi', 'Sita', 'John', 'Priya', 'Kiran', 'Kiran'],
    'Age': [25, np.nan, 30, 22, 45, 45],
    'City': ['Hyderabad', 'Mumbai', None, 'Chennai', 'Delhi', 'Delhi'],
    'Purchase_Amount': [5000, 7000, 6500, 8000, 120000, 120000]
}
df = pd.DataFrame(data)
print("Original Dataset:")
print(df)
print("\nDataset Information:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Records:")
print(df.duplicated().sum())
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['City'] = df['City'].fillna("Unknown")
print("\nAfter Handling Missing Values:")
print(df)
df = df.drop_duplicates()
print("\nAfter Removing Duplicates:")
print(df)
Q1 = df['Purchase_Amount'].quantile(0.25)
Q3 = df['Purchase_Amount'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df[
    (df['Purchase_Amount'] < lower_bound) |
    (df['Purchase_Amount'] > upper_bound)
]
print("\nDetected Outliers:")
print(outliers)
df['Customer_Category'] = np.where(
    df['Purchase_Amount'] > 7000,
    'Premium',
    'Regular'
)
print("\nFinal Cleaned Dataset:")
print(df)
df.to_csv("cleaned_dataset.csv", index=False)
print("\nCleaned dataset saved as 'cleaned_dataset.csv'")