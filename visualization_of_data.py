import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned data
df = pd.read_csv('cleaned_customer_data_with_churn.csv')

# Set seaborn style
sns.set(style='whitegrid')
plt.figure(figsize=(10, 6))

# 1. Gender Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Gender', data=df)
plt.title('Gender Distribution')
plt.show()

# 2. Age Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['Age'], kde=True, bins=20)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.show()

# 3. Tenure Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Tenure', data=df)
plt.title('Tenure Distribution')
plt.xlabel('Tenure (Years)')
plt.show()

# 4. Balance Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['Balance'], kde=True, bins=20)
plt.title('Balance Distribution')
plt.xlabel('Balance')
plt.show()

# 5. NumOfProducts Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='NumOfProducts', data=df)
plt.title('Number of Products Distribution')
plt.xlabel('NumOfProducts')
plt.show()

# 6. HasCrCard Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='HasCrCard', data=df)
plt.title('Credit Card Ownership')
plt.xlabel('HasCrCard (0=No, 1=Yes)')
plt.show()

# 7. IsActiveMember Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='IsActiveMember', data=df)
plt.title('Active Membership Distribution')
plt.xlabel('IsActiveMember (0=No, 1=Yes)')
plt.show()

# 8. EstimatedSalary Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['EstimatedSalary'], kde=True, bins=20)
plt.title('Estimated Salary Distribution')
plt.xlabel('EstimatedSalary')
plt.show()

# 9. Churn Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Churn', data=df)
plt.title('Churn Distribution')
plt.xlabel('Churn (0=No, 1=Yes)')
plt.show()


# Visualizing relationships between features and churn

# 1. Gender vs Churn
plt.figure(figsize=(6, 4))
sns.countplot(x='Gender', hue='Churn', data=df)
plt.title('Gender vs Churn')
plt.show()

# 2. Age vs Churn (Box plot)
plt.figure(figsize=(6, 4))
sns.boxplot(x='Churn', y='Age', data=df)
plt.title('Age Distribution by Churn')
plt.show()

# 3. Tenure vs Churn
plt.figure(figsize=(6, 4))
sns.boxplot(x='Churn', y='Tenure', data=df)
plt.title('Tenure vs Churn')
plt.show()

# 4. Balance vs Churn
plt.figure(figsize=(6, 4))
sns.boxplot(x='Churn', y='Balance', data=df)
plt.title('Balance vs Churn')
plt.show()

# 5. NumOfProducts vs Churn
plt.figure(figsize=(6, 4))
sns.countplot(x='NumOfProducts', hue='Churn', data=df)
plt.title('Number of Products vs Churn')
plt.show()

# 6. HasCrCard vs Churn
plt.figure(figsize=(6, 4))
sns.countplot(x='HasCrCard', hue='Churn', data=df)
plt.title('Credit Card Ownership vs Churn')
plt.xlabel('Has Credit Card (0 = No, 1 = Yes)')
plt.show()

# 7. IsActiveMember vs Churn
plt.figure(figsize=(6, 4))
sns.countplot(x='IsActiveMember', hue='Churn', data=df)
plt.title('Active Membership vs Churn')
plt.xlabel('Is Active Member (0 = No, 1 = Yes)')
plt.show()

# 8. EstimatedSalary vs Churn
plt.figure(figsize=(6, 4))
sns.boxplot(x='Churn', y='EstimatedSalary', data=df)
plt.title('Estimated Salary vs Churn')
plt.show()
