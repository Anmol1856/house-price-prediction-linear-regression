import joblib

# Load trained model
model = joblib.load("models/linear_regression.pkl")

# Example prediction
prediction = model.predict([[1200, 2, 1, 2]])

print(f"Predicted House Price: {prediction[0]:.2f} Lakhs")