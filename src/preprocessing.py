import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_housing.csv")

# Create BHK column
df["bhk"] = df["size"].apply(lambda x: int(x.split(" ")[0]))

# Function to check valid numeric sqft
def is_float(x):
    try:
        float(x)
    except:
        return False
    return True

# Keep only numeric sqft rows
df = df[df["total_sqft"].apply(is_float)]

# Convert sqft to float
df["total_sqft"] = df["total_sqft"].astype(float)

print("Final Dataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

# Save processed dataset
df.to_csv("dataset/final_housing.csv", index=False)

print("\nFinal dataset saved successfully.")