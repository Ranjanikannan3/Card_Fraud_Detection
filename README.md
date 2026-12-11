# Card Fraud Detection

## Project Overview
This project demonstrates how machine learning can identify potentially fraudulent card transactions. It uses transaction amount, merchant category, transaction time, and device type to predict whether a transaction is fraudulent.

The dataset in this repository is **synthetic sample data created for learning and demonstration**. It is not real customer or banking data and should not be used to make real financial decisions.

## Dataset

File: `card_fraud_data.csv`

| Column | Description | Type |
|---|---|---|
| `amount` | Transaction amount | Numeric |
| `merchant` | Merchant category | Categorical |
| `time` | Time period of the transaction | Categorical |
| `device` | Device or channel used for the transaction | Categorical |
| `fraud` | Target label: `Yes` or `No` | Target |

- Each row represents one card transaction.
- `fraud` is the value to predict.
- The sample data intentionally contains fewer fraudulent transactions than genuine transactions to illustrate class imbalance.

## Algorithm
A **Random Forest Classifier** is a suitable starting algorithm for this dataset. It combines multiple decision trees and can learn non-linear relationships between transaction features.

Other possible choices include Gradient Boosting or XGBoost. The best model should be selected using validation results rather than assumed in advance.

## Evaluation
Accuracy alone can be misleading when fraudulent transactions are rare. Focus on:

- **Recall:** Of all actual fraudulent transactions, how many did the model detect?
- **Precision:** Of all transactions flagged as fraud, how many were actually fraud?
- **Confusion matrix:** Shows true positives, false positives, true negatives, and false negatives.

For this use case, a missed fraudulent transaction (false negative) can be costly. Compare recall while maintaining an acceptable precision level, as described in the project reference slide.

## Run the project

Install the required packages:

```bash
pip install pandas scikit-learn
```

Example starter code:

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Load the dataset
data = pd.read_csv("card_fraud_data.csv")

# Separate input features (X) and target (y)
X = data[["amount", "merchant", "time", "device"]]
y = data["fraud"].map({"No": 0, "Yes": 1})

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert categorical columns into numeric values
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         ["merchant", "time", "device"])
    ],
    remainder="passthrough"
)

# Build and train the Random Forest pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    ))
])

model.fit(X_train, y_train)

# Evaluate the model
predictions = model.predict(X_test)
print(classification_report(y_test, predictions, target_names=["Not Fraud", "Fraud"]))
print(confusion_matrix(y_test, predictions))
```

## Important Notes
- This is a starter dataset and example workflow, not a production fraud detection system.
- Real fraud detection requires privacy-safe, representative transaction data, careful validation, threshold selection, and monitoring.
- Synthetic patterns in this dataset are simplified and may make the learning task easier than real-world fraud detection.
