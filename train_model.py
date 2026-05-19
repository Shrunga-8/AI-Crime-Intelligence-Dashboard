import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

# Load dataset (correct file with numeric columns)
data = pd.read_csv('datasets/crime_data.csv', index_col=0)

# Remove missing values
data = data.dropna()

# Select numeric feature columns and target
feature_columns = ['Rape', 'K&A', 'DD', 'AoW', 'AoM', 'DV', 'WT']
X = data[feature_columns]

# Encode the `State` column as the target
state_encoder = LabelEncoder()
y = state_encoder.fit_transform(data['State'])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# Save files
joblib.dump(model, 'crime_model.pkl')
joblib.dump(state_encoder, 'state_encoder.pkl')

print("Model and encoder saved successfully!")