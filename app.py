import streamlit as st
import joblib
import numpy as np

# Load saved model and scaler
model = joblib.load("model.joblib")
scaler = joblib.load("scaled.joblib")

st.title("Spam Message Detection App")
st.write("Enter a message to check whether it is Spam or Ham.")

# Text input
message = st.text_area("Enter your message here:")

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        try:
            # Transform input (assuming scaler expects numerical vector input)
            message_array = np.array([message])
            
            # If you used vectorizer before scaling, load and use it here
            # Example:
            # vectorizer = joblib.load("vectorizer.joblib")
            # message_vector = vectorizer.transform(message_array)
            # scaled_input = scaler.transform(message_vector.toarray())

            # If scaler directly handles the transformed data:
            scaled_input = scaler.transform(message_array.reshape(-1, 1))

            prediction = model.predict(scaled_input)

            if prediction[0] == 1:
                st.error("Prediction: Spam 🚫")
            else:
                st.success("Prediction: Ham ✅")

        except Exception as e:
            st.error(f"Error during prediction: {e}")