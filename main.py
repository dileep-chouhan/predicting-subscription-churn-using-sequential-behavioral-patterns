import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
# Simulate user behavior data
num_users = 500
data = {
    'user_id': range(1, num_users + 1),
    'login_frequency': np.random.poisson(lam=5, size=num_users), # Logins per week
    'avg_session_duration': np.random.normal(loc=30, scale=10, size=num_users), # Minutes
    'feature_usage': np.random.randint(1, 5, size=num_users), # Number of features used
    'churned': np.random.binomial(1, 0.2, size=num_users) # Churn (0 = No, 1 = Yes)
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering ---
# No significant cleaning needed for this synthetic data.  
# However, in real-world scenarios, this step would be crucial.
# --- 3. Exploratory Data Analysis (EDA) ---
# Visualize churn rate
plt.figure(figsize=(8, 6))
sns.countplot(x='churned', data=df)
plt.title('Churn Distribution')
plt.xlabel('Churned (0=No, 1=Yes)')
plt.ylabel('Number of Users')
plt.savefig('churn_distribution.png')
print("Plot saved to churn_distribution.png")
# --- 4. Predictive Modeling ---
# Prepare data for modeling
X = df[['login_frequency', 'avg_session_duration', 'feature_usage']]
y = df['churned']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train a RandomForestClassifier (you can experiment with other models)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
# Make predictions
y_pred = model.predict(X_test)
# Evaluate the model
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2f}")
# --- 5. Feature Importance ---
feature_importances = pd.Series(model.feature_importances_, index=X.columns)
plt.figure(figsize=(8,6))
feature_importances.plot(kind='bar')
plt.title('Feature Importances')
plt.ylabel('Importance')
plt.savefig('feature_importances.png')
print("Plot saved to feature_importances.png")