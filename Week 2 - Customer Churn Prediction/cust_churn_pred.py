# CUSTOMER CHURN PREDICTION USING LOGISTIC REGRESSION

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# STEP 2: LOAD THE DATASET

data = pd.read_csv('customer.csv')

print("DATASET LOADED SUCCESSFULLY")

print("\nDataset Shape:")
print(data.shape)

print("\nFirst Five Rows:")
print(data.head())

print("\nDataset Information:")
data.info()


# STEP 3: DATA CLEANING

# Convert TotalCharges into numeric format
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')

# Remove duplicate records
data = data.drop_duplicates()

# Remove rows with missing values
data = data.dropna(subset=['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn'])

print("\nDATA CLEANING COMPLETED")

print("\nCleaned Dataset Shape:")
print(data.shape)

print("\nMissing Values:")
print(data.isnull().sum())


# STEP 4: SELECT FEATURES AND TARGET VARIABLE

features = ['tenure','MonthlyCharges','TotalCharges','Contract','InternetService','PaymentMethod','OnlineSecurity','TechSupport','PaperlessBilling']

# Independent variables
X = data[features].copy()

# Dependent variable
y = data['Churn'].map({'Yes': 1, 'No': 0})

print("\nFEATURES SELECTED:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())


# STEP 5: PREPROCESS CATEGORICAL DATA

# One-Hot Encoding
X_encoded = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nCATEGORICAL DATA ENCODED SUCCESSFULLY")

print("\nEncoded Features:")
print(X_encoded.head())


# STEP 6: SPLIT THE DATASET

X_train, X_test, y_train, y_test = train_test_split(X_encoded,y,test_size=0.2,random_state=42,stratify=y)

print("\nDATASET SPLIT SUCCESSFULLY")

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# STEP 7: SCALE NUMERICAL FEATURES

scaler = StandardScaler()

cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

X_train = X_train.copy()
X_test = X_test.copy()

# Fit scaler on training data
X_train[cols] = scaler.fit_transform(X_train[cols])

# Transform testing data
X_test[cols] = scaler.transform(X_test[cols])

print("\nFEATURE SCALING COMPLETED")


# STEP 8: TRAIN LOGISTIC REGRESSION MODEL

model = LogisticRegression(max_iter=1000,random_state=42)

model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")

print("\nModel Intercept:")
print(model.intercept_[0])

print("\nModel Coefficients:")
print(model.coef_[0])


# STEP 9: PREDICT CUSTOMER CHURN

y_pred = model.predict(X_test)

# Calculate churn probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Compare actual and predicted values
result = pd.DataFrame({'Actual Churn': y_test.values,'Predicted Churn': y_pred,'Churn Probability': np.round(y_prob, 3)})

print("\nACTUAL VS PREDICTED CHURN:")
print(result.head(10))


# STEP 10: EVALUATE MODEL PERFORMANCE

# Calculate accuracy
acc = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(f"Accuracy: {acc:.2%}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

# Classification Report
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))


# STEP 11: DISPLAY CONFUSION MATRIX

plt.figure(figsize=(6, 4))

plt.imshow(cm, interpolation='nearest')
plt.title('Customer Churn Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')

plt.xticks([0, 1], ['Stay (0)', 'Churn (1)'])
plt.yticks([0, 1], ['Stay (0)', 'Churn (1)'])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j],
                 ha='center', va='center')

plt.colorbar()
plt.tight_layout()
plt.show()


# STEP 12: PREDICT CHURN FOR A NEW CUSTOMER

new_cust = pd.DataFrame([{
    'tenure': 3,
    'MonthlyCharges': 85.0,
    'TotalCharges': 255.0,
    'Contract': 'Month-to-month',
    'InternetService': 'Fiber optic',
    'PaymentMethod': 'Electronic check',
    'OnlineSecurity': 'No',
    'TechSupport': 'No',
    'PaperlessBilling': 'Yes'
}])

# Apply the same encoding used during training
new_enc = pd.get_dummies(new_cust, drop_first=True, dtype=int)

# Match training feature columns
new_enc = new_enc.reindex(columns=X_encoded.columns, fill_value=0)

# Apply the previously fitted scaler
new_enc[cols] = scaler.transform(new_enc[cols])

# Predict churn
new_prediction = model.predict(new_enc)

new_probability = model.predict_proba(new_enc)[:, 1]

print("\nNEW CUSTOMER PREDICTION:")

if new_prediction[0] == 1:
    print("Prediction: Customer is likely to Churn")
else:
    print("Prediction: Customer is likely to Stay")

print(f"Churn Probability: {new_probability[0]:.2%}")
