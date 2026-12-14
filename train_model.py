
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from ucimlrepo import fetch_ucirepo

# Load Dataset
heart = fetch_ucirepo(id=45)

X = heart.data.features
y = heart.data.targets

# Clean Data
X = X.replace("?", pd.NA)
X = X.apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(y.iloc[:, 0], errors="coerce")

data = X.copy()
data["target"] = y
data = data.dropna()

X = data.drop("target", axis=1)
y = (data["target"] > 0).astype(int)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate Model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Save Model
import joblib
joblib.dump(model, "heart_model.pkl")
joblib.dump(list(X.columns), "model_columns.pkl")

print("Model Saved Successfully!")
