import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


# Dataset
data = {
    "Experience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Salary": [25000, 30000, 38000, 45000, 50000,
               58000, 65000, 72000, 80000, 90000]
}

df = pd.DataFrame(data)


# Display dataset
print("\nDataset")
print(df)


# Features and target
X = df[["Experience"]]
y = df["Salary"]


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Train model
model = LinearRegression()

model.fit(X_train, y_train)


# Print slope and intercept
print(f"\nSlope (Coefficient): {model.coef_[0]:.2f}")

print(f"Intercept: {model.intercept_:.2f}")


# Predict salary
experience_value = pd.DataFrame({
    "Experience": [5.5]
})

predicted_salary = model.predict(
    experience_value
)

print(
    f"\nPredicted Salary for 5.5 years experience: "
    f"{predicted_salary[0]:.2f}"
)


# Visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Experience"],
    df["Salary"],
    label="Actual Data"
)

plt.plot(
    df["Experience"],
    model.predict(X),
    color="red",
    label="Regression Line"
)

plt.xlabel("Years of Experience")
plt.ylabel("Salary")

plt.title("Salary Prediction using Linear Regression")

plt.legend()

plt.savefig("salary_prediction_graph.png")

print("\nSaved salary_prediction_graph.png")

print("\nTask Completed")