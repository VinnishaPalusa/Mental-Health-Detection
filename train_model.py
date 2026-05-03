import pandas as pd
import numpy as n
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

df = pd.read_csv("data/Sleep_health_and_lifestyle_dataset.csv")
df = df.drop(columns=["Person ID", "Blood Pressure"], errors="ignore")
df.dropna(inplace=True)

le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

features = ['Age', 'Sleep Duration', 'Stress Level', 'Physical Activity Level', 'Heart Rate', 'Daily Steps']
target = 'Sleep Disorder'

X = df[features]
y = df[target]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")

print("✅ Model, scaler, and encoder saved successfully!")
