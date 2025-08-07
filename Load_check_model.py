import pandas as pd
import pickle
from sklearn.metrics import classification_report, accuracy_score
from featureengineering import feature_engineering

# Step 1: Load the test data
test_data = pd.DataFrame({
    'CustomerID': ['CUST1001', 'CUST1002', 'CUST1003'],
    'Gender': ['Female', 'Male', 'Female'],
    'Age': [35, 42, 23],
    'Tenure': [5, 2, 3],
    'Balance': [75000.0, 34000.5, 15000.0],
    'NumOfProducts': [1, 2, 1],
    'HasCrCard': [1, 0, 1],
    'IsActiveMember': [1, 0, 1],
    'EstimatedSalary': [50000.0, 60000.0, 45000.0],
    'Churn': ['No', 'Yes', 'No']  # True labels
})

# Step 2: Separate true labels before transformation
y_true = test_data['Churn'].map({'No': 0, 'Yes': 1})  # Ensure numeric format
X_test = test_data.drop(columns=['CustomerID', 'Churn'])

# Step 3: Apply feature engineering

X_test_transformed = feature_engineering(X_test)

# Step 4: Load trained model
with open("random_forest_model.pkl", "rb") as f:
    model = pickle.load(f)

# Step 5: Predict using the model
y_pred = model.predict(X_test_transformed)

# Step 6: If predictions are in 'Yes'/'No', map them to 0/1
if y_pred.dtype == object:
    y_pred = pd.Series(y_pred).map({'No': 0, 'Yes': 1})

# Step 7: Evaluate
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Classification Report:\n", classification_report(y_true, y_pred))
