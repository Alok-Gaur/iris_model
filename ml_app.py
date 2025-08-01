import streamlit as st
import pickle
# from sklearn.datasets import load_iris
target_names = ['setosa','versicolor', 'virginica']

# Sidebar inputs
st.sidebar.header("Input Features")
sepal_length = st.sidebar.slider('Sepal length (cm)', 4.30, 7.90)
sepal_width = st.sidebar.slider('Sepal width (cm)', 2.0, 4.40)
petal_length = st.sidebar.slider('Petal length (cm)', 1.0, 6.90)
petal_width = st.sidebar.slider('Petal width (cm)', 0.10, 2.50)

# Input data
input_data = [[sepal_length, sepal_width, petal_length, petal_width]]

with open("models/iris_model.pkl", 'rb') as f:
    model = pickle.load(f)
# Prediction
prediction = model.predict(input_data)
prediction_proba = model.predict_proba(input_data)

# Output
st.title("Iris Flower Prediction App")
st.write("This app predicts the **Iris flower type** based on input features.")

st.subheader("Prediction")
st.write(f"Predicted class: {target_names[prediction[0]]}")

st.subheader("Prediction Probabilities")
for i, prob in enumerate(prediction_proba[0]):
    st.write(f"{target_names[i]}: {prob:.2f}")

