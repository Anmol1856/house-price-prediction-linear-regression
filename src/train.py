import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib

# Load processed dataset
df = pd.read_csv("dataset/final_housing.csv")

# Select useful features
X = df[["total_sqft", "bath", "balcony", "bhk"]]

# Target column
y = df["price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print(f"R2 Score: {accuracy:.4f}")

# Save model
joblib.dump(model, "models/linear_regression.pkl")

print("\nModel saved successfully.")