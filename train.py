import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# Load the data
df = pd.read_csv('data.csv')

# Display basic information
print("Dataset Shape:", df.shape)
print("\nFirst few rows:")
print(df.head())
print("\nClass Distribution:")
print(df['Plant_Health_Status'].value_counts())

# Define features and target
feature_cols = [
    "Soil_Moisture",
    "Ambient_Temperature",
    "Soil_Temperature",
    "Humidity",
    "Light_Intensity"
]

X = df[feature_cols]
y = df['Plant_Health_Status']



# Split the data (keep 50 samples for testing, rest for training)
total_samples = len(X)
test_size = 50

if total_samples <= 50:
    print(f"\nWarning: Dataset has only {total_samples} samples. Using 20% for testing.")
    test_size = 0.2

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)

print(f"\nTotal samples: {total_samples}")
print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# Train Random Forest model
print("\nTraining Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False) 

#print("\nFeature Importance:")
#print(feature_importance)

# Save the model
model_filename = 'plant_health_model.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(rf_model, f)
print(f"\n✓ Model saved as '{model_filename}'")

# Save feature column names for later use
feature_info = {
    'feature_columns': feature_cols,
    'classes': rf_model.classes_.tolist()
}
with open('model_info.pkl', 'wb') as f:
    pickle.dump(feature_info, f)
print("✓ Model info saved as 'model_info.pkl'")



