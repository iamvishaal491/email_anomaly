import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv(r"V:\Projects\MLE_project\dataset\preprocessed_spam_ham_phishing.csv")

# Features and labels
X = df.drop('label', axis=1)
y = df['label']

# Encode labels if they are categorical
if y.dtype == 'object':
    le = LabelEncoder()
    y = le.fit_transform(y)
    print("Label classes:", le.classes_)
else:
    le = None

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define XGBoost model
model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
print(" Accuracy:", accuracy_score(y_test, y_pred))
print("\n Classification Report:\n", classification_report(y_test, y_pred))

# Feature importance
importances = model.feature_importances_
feat_imp_df = pd.DataFrame({'feature': X.columns, 'importance': importances})
feat_imp_df = feat_imp_df.sort_values(by='importance', ascending=False)
top_features = feat_imp_df['feature'].head(5).tolist()

print("\nTop 5 features used for prediction:", top_features)

# User input for prediction
print("\n--- Enter feature values to predict email type ---")
user_inputs = []
for feature in top_features:
    while True:
        val = input(f"Enter value for {feature} (0 = absent, 1 = present): ")
        if val in ['0', '1']:
            user_inputs.append(int(val))
            break
        else:
            print("Please enter 0 or 1.")

# Build input row (all 0s by default)
full_input = pd.DataFrame([[0] * X.shape[1]], columns=X.columns)

# Fill only selected features
for f, v in zip(top_features, user_inputs):
    full_input.at[0, f] = v

# Prediction
pred = model.predict(full_input)

# Decode label
if le is not None:
    pred_label = le.inverse_transform(pred)
else:
    pred_label = pred

# Print result
if pred_label[0] == 0:
    pred_label = 'spam'
elif pred_label[0] == 1:
    pred_label = 'ham'
elif pred_label[0] == 2:
    pred_label = 'phishing'

print(f"\nPredicted email type: {pred_label}")
