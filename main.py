import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Dummy Dataset Banayein
np.random.seed(42)

data = {
    'Distance': np.random.uniform(2, 25, 20),
    'Traffic_Level': np.random.randint(1, 4, 20),
    'Earning': np.random.randint(50, 400, 20),
    'Time_of_Day': np.random.randint(1, 3, 20),
    'Ride_Accepted': np.random.randint(0, 2, 20)
}

df = pd.DataFrame(data)
print("--- Dataset ki Pehli 5 Rows ---")
print(df.head(), "\n")

# 2. Features (X) aur Target (y) ko Alag Karein
X = df[['Distance', 'Traffic_Level', 'Earning', 'Time_of_Day']]
y = df['Ride_Accepted']

# 3. Data ko Training aur Testing mein Baantein
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Logistic Regression Model ko Train Karein
model = LogisticRegression()
model.fit(X_train, y_train)

# Model ki Accuracy check karein
predictions = model.predict(X_test)
print(f"Model ki Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%\n")

# 5. Nayi Condition par Prediction Karke Dikhayein
nayi_ride = pd.DataFrame([[15, 3, 150, 2]], columns=['Distance', 'Traffic_Level', 'Earning', 'Time_of_Day'])
prediction = model.predict(nayi_ride)

print("--- Nayi Ride ke liye Prediction ---")
if prediction[0] == 1:
    print("Prediction: Driver Ride Accept Karega (1)")
else:
    print("Prediction: Driver Ride Reject Karega (0)")
