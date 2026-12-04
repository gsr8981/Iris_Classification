import pickle 
import streamlit as st
import numpy as np

scaler_file = pickle.load(open('scaler.pkl', 'rb')) 
model_file = pickle.load(open('model.pkl', 'rb'))

def pred_output(user_input):
    scaled_input = scaler_file.transform(np.array(user_input).reshape(-1,4))
    ypred = model_file.predict(scaled_input)
    return ypred[0]

def main(): 
    st.title('Dementia Propensity Predictor')

    st.divider()

    # Input Variables
    gender = st.text_input('Enter the Gender (male-1 or female-0)')
    education = st.text_input('Enter the years of Education from 6 to 23')
    brain_size = st.text_input('Enter the Brain Size (nWBV) from 0.644 to 0.837')
    social_economical_status = st.text_input('Enter the Social Economical Status in (Cm) where 1 is the lowest and 5 is the highest')
    cognitive_score = st.text_input('Enter the Cognitive Score (MMSE_Bin) as follows: super ager-0, normal-1, mild-2, severe-3, very severe-4, where 0 is the best and 4 is the worst)

    if gender.isalpha() or education.isalpha() or  brain_size.isalpha() or social_economical_status.isalpha() or cognitive_score.isalpha():
        st.error("Input must be a Numeric!", icon='🚨')
        st.error("It seems some given input was not a Numeric Value!!", icon='🤔')

    # Button to predict
    if st.button('Predict'):
        user_input = [sepalLength, sepalWidth, petalLength, petalWidth]
        make_prediction = pred_output(user_input)
        st.success(make_prediction)
    
if __name__ == '__main__':
    main()

