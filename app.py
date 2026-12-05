#Import Librariesimport pickle 
import streamlit as st
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df = pd.read_csv('alzheimer.csv')

# Set nonnumerical columns to numeric if needed
df.loc[:, 'Gender_Numeric'] = df['Gender'].map({'M': 1, 'F': 0})
df.loc[:, 'MMSE_Bins_Numeric'] = df['MMSE_Bins'].map({'Super_Ager': 0, 'Normal': 1, 'Mild': 2, 'Severe': 3, 'Very_Severe': 4})

# 1. Filter out 'Converted' if you want a clean binary choice, or map to 0 and 1
# Let's create a clean target where Demented = 1, Nondemented = 0
binary_df = df[df['Group'].isin(['Demented', 'Nondemented'])].copy()
binary_df.loc[:, 'Target'] = binary_df['Group'].map({'Demented': 1, 'Nondemented': 0})

# 2. Select the key factors you want to analyze.  Omitting CDR as I am avoiding the system the answer in advance.

features = ['Gender_Numeric','Age', 'EDUC', 'SES', 'nWBV', 'MMSE_Bins_Numeric', 'eTIV', 'Raw_Brain_Vol']

# 3. Clean missing values
ml_df = binary_df[features + ['Target']].dropna()

Xc = ml_df[features]
yc = ml_df['Target']

Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.2, random_state=42, stratify=yc)

# 4. Fit RFC
rfc = RandomForestClassifier(n_estimators=200, random_state=42)
rfc.fit(Xc_train, yc_train)

# 5. Predict & accuracy
y_pred = rfc.predict(Xc_test)
acc = accuracy_score(yc_test, y_pred)
print(f"Accuracy: {acc:.4f}")

# 6. Plot Confusion matrix
cm = confusion_matrix(yc_test, y_pred)
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.show()

# 7. Extract which factors are most predominant
importances = pd.DataFrame({
    'Feature': features,
    'Importance': rfc.feature_importances_
}).sort_values(by='Importance', ascending=False)

# 8. Feature importance plot

print("--- Leading Factors Ranked by ML Model Importance ---")
print(importances)

# 9. Bar Plot
rfc.feature_importances_
plt.bar(Xc.columns, rfc.feature_importances_)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.show()

FEATURES = ['Gender_Numeric', 'Age', 'EDUC', 'SES', 'nWBV', 'MMSE_Bins_Numeric', 'eTIV', 'Raw_Brain_Vol']

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

def main(): 
    st.title('Dementia Propensity Predictor')

    st.divider()

    # Button to predict
    if st.button('Predict whether Dementia-1 or Nondementia-0'):
        try:
            values = [float(v) for v in raw]
        except ValueError:
            st.error("Input must be a Numeric!", icon='🚨')
            st.error("It seems some given input was empty or not a Numeric Value!!", icon='🤔')
            return
            
        # The model was trained with Raw_Brain_Vol = nWBV * eTIV as an 8th feature
        values.append(values[4] * values[6])
        user_input = pd.DataFrame([values], columns=FEATURES)
        output = int(model.predict(user_input)[0])
        st.success('The patient is a good candidate for having alzheimers if the score is 1, as he/she may have '
                   f'or is likely to eventually have dementia. Your score is {output}.')
            
if __name__ == '__main__':
    main()


