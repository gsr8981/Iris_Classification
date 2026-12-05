import pickle 
import streamlit as st
import numpy as np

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


