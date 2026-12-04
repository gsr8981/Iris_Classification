import pickle 
import streamlit as st
import numpy as np

model_file = pickle.load(open('model.pkl', 'rb'))

def main(): 
    st.title('Dementia Propensity Predictor')

    st.divider()

    # Input Variables
    Gender_Numeric = st.text_input('Enter the Gender (male-1 or female-0)')
    Age = st.text_input('Enter the Age (years)')
    EDUC = st.text_input('Enter the years of Education from 6 to 23')
    SES = st.text_input('Enter the Social Economical Status in (Cm) where 1 is the lowest and 5 is the highest')
    nWBV = st.text_input('Enter the Brain Tissue vs Skull Volume (nWBV) from 0.644 to 0.837, which reprensents the fraction of intracranial volume that is brain tissue')
    MMSE_Bins_Numeric = st.text_input('Enter the Cognitive Score (MMSE_Bin) as follows: super ager-0, normal-1, mild-2, severe-3, very severe-4, where 0 is the best and 4 is the worst')
    eTIV = st.text_input('Enter the eTIV Score from 1106 to 2205 (cm^3), which is the estimated total intracranial volume')
    
    if Gender_Numeric.isalpha() or Age.isalpha() or EDUC.isalpha() or  nWBV.isalpha() or SES.isalpha() or MMSE_Bins_Numeric.isalpha() or eTIV.isalpha():
        st.error("Input must be a Numeric!", icon='🚨')
        st.error("It seems some given input was not a Numeric Value!!", icon='🤔')

    # Button to predict
    if st.button('Predict whether Dementia-1 or Nondementia-0'):
        user_input = 
        make_prediction = model.predict([[Gender_Numeric, Age, EDUC, SES, nWBV, MMSE_Bins_Numeric, eTIV]])
        output = make_prediction[0]
        st.success (f'The patient id good candidate for having alzheimers if the score is 1 as he/she may have or is likely to eventually have dementia.   Your score is {output}'.format(output))

if __name__ == '__main__':
    main()

