import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("🚀 Starting Breast Cancer Detection Model Training...\n")

# 1. Load the data
# Make sure data.csv is in the same directory as this script
df = pd.read_csv('data.csv')
print("✅ Dataset loaded successfully!")

# 2. Data Cleaning & Preprocessing
# Dropping empty or irrelevant columns often found in this dataset
if 'Unnamed: 32' in df.columns:
    df = df.drop('Unnamed: 32', axis=1)
if 'id' in df.columns:
    df = df.drop('id', axis=1)

# Encode the target variable (Malignant = 1, Benign = 0)
le = LabelEncoder()
df['diagnosis'] = le.fit_transform(df['diagnosis'])

# Split into features (X) and target (y)
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# 3. Train/Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Feature Scaling (Important for consistent ML performance)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Train the Model (Random Forest for high accuracy)
print("🧠 Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate the Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%\n")
print("📊 Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# 7. Generate Visualization for LinkedIn Video
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign', 'Malignant'], 
            yticklabels=['Benign', 'Malignant'])
plt.title('Breast Cancer Detection - Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')

# Save the plot as an image
plt.savefig('confusion_matrix.png')
print("\n📸 Saved 'confusion_matrix.png' in your folder. Show this in your video!")