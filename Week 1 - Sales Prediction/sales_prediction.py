# SALES PREDICTION USING MACHINE LEARNING
# ALGORITHM USED: LINEAR REGRESSION
# DATASET: SUPERSTORE

# STEP 1: IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# STEP 2: LOAD THE DATASET
data = pd.read_csv("superstore.csv", encoding="latin1")
print("First 5 Records:")
print(data.head())

# STEP 3: UNDERSTAND THE DATASET
print("\nDataset Shape:")
print(data.shape)
print("\nColumn Names:")
print(data.columns)
print("\nDataset Information:")
data.info()
print("\nStatistical Summary:")
print(data.describe())

# STEP 4: DATA CLEANING
# REMOVE DUPLICATE RECORDS
data = data.drop_duplicates()
print("\nShape After Removing Duplicates:")
print(data.shape)

# REMOVE ROWS WITH MISSING VALUES
data = data.dropna(subset=["Quantity", "Discount", "Sales"])

# CONVERT COLUMNS INTO NUMERIC FORMAT
data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
data["Discount"] = pd.to_numeric(data["Discount"], errors="coerce")
data["Sales"] = pd.to_numeric(data["Sales"], errors="coerce")

# REMOVE ROWS WITH INVALID NUMERIC VALUES
data = data.dropna(subset=["Quantity", "Discount", "Sales"])

# REMOVE INVALID VALUES
data = data[(data["Quantity"] > 0) & (data["Discount"] >= 0) & (data["Sales"] >= 0)]
print("\nDataset Shape After Cleaning:")
print(data.shape)

# STEP 5: FEATURE SELECTION
# INDEPENDENT VARIABLES (INPUT FEATURES)
X = data[["Quantity", "Discount"]]

# DEPENDENT VARIABLE (TARGET)
y = data["Sales"]

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

# STEP 6: TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining Data Shape:")
print(X_train.shape)
print("\nTesting Data Shape:")
print(X_test.shape)

# STEP 7: CREATE LINEAR REGRESSION MODEL
model = LinearRegression()

# STEP 8: TRAIN THE MODEL
model.fit(X_train, y_train)
print("\nModel Training Completed!")

# STEP 9: DISPLAY MODEL PARAMETERS
print("\nIntercept:")
print(model.intercept_)
print("\nCoefficients:")
print(model.coef_)

# STEP 10: PREDICT SALES
y_pred = model.predict(X_test)
print("\nPredicted Sales:")
print(y_pred[:10])

# STEP 11: COMPARE ACTUAL AND PREDICTED VALUES
result = pd.DataFrame({"Actual Sales": y_test.values, "Predicted Sales": y_pred})
print("\nComparison of Actual and Predicted Sales:")
print(result.head(10))

# STEP 12: EVALUATE THE MODEL
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nMODEL EVALUATION")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# STEP 13: PREDICT SALES FOR A NEW ORDER
new_order = pd.DataFrame({"Quantity": [5], "Discount": [0.10]})
predicted_sales = model.predict(new_order)
print("\nNew Order Details:")
print(new_order)
print("\nPredicted Sales:")
print(predicted_sales[0])


# STEP 14: VISUALIZE PREDICTIONS
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()



