import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# Load dataset
file_path = "large_chronic_disease_dataset.csv"
df = pd.read_csv(file_path)

# Handling Missing Values
df.fillna(df.select_dtypes(include=[np.number]).mean(), inplace=True)

# Handling Categorical Features (if any)
categorical_cols = df.select_dtypes(include=['object']).columns
label_encoders = {}

for col in categorical_cols:
    if col != 'Disease':  # Encode all categorical except target
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le  # Store encoders for later use

# Encode the 'Disease' column
disease_encoder = LabelEncoder()
df['Disease'] = disease_encoder.fit_transform(df['Disease'])

# Print Disease Label Mapping
print("Disease Label Encoding:")
for i, label in enumerate(disease_encoder.classes_):
    print(f"{i} -> {label}")

# Splitting Features and Target
X = df.drop(columns=['Disease'])  # Features
y = df['Disease']  # Target variable

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Print sample feature values before and after scaling
print("Sample Features (Before Scaling):", X.iloc[0].values)
print("Sample Features (After Scaling):", X_scaled[0])
print("Sample Target Label:", y.iloc[0])

# Stratified Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# Model Training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')
print(classification_report(y_test, y_pred))

# Confusion Matrix Visualization
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
            xticklabels=disease_encoder.classes_, yticklabels=disease_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Feature Importance Visualization
feature_importance = model.feature_importances_
plt.figure(figsize=(10, 5))
sns.barplot(x=X.columns, y=feature_importance)
plt.xticks(rotation=90)
plt.title('Feature Importance')
plt.show()

# Save Model and Scaler
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)

with open('disease_encoder.pkl', 'wb') as file:
    pickle.dump(disease_encoder, file)

# Save Label Encoders (if categorical features exist)
if label_encoders:
    with open('label_encoders.pkl', 'wb') as file:
        pickle.dump(label_encoders, file)

print("Model, Scaler, and Encoders saved successfully!")
