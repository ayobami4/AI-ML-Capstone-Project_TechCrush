# Livestock Disease Prediction and Risk Assessment System

## Live Application

**Try the deployed application here:**

[Launch Livestock Disease Prediction App](https://ai-ml-capstone-projecttechcrush-g2dnzt3tvxhnssmjr5zisu.streamlit.app/)

The application is publicly accessible through Streamlit Community Cloud.

## Project Overview

This project is a machine learning-based application designed to predict livestock diseases, assess disease severity, and provide management recommendations based on selected animal characteristics and reported symptoms.

The application uses a three-stage prediction pipeline built with Logistic Regression models and deployed through Streamlit.

## Features

- Predicts five livestock disease categories:
  - Anthrax
  - Blackleg
  - Foot and Mouth Disease
  - Lumpy Virus
  - Pneumonia
- Assesses predicted disease severity.
- Generates a management recommendation.
- Provides additional veterinary safety guidance.
- Offers an interactive web interface.

## Machine Learning Pipeline

The system consists of three stages:

1. **Disease Prediction:** Predicts the disease using animal type, age, temperature, and three symptoms.
2. **Severity Assessment:** Predicts severity using the original input features and the predicted disease.
3. **Recommendation Prediction:** Generates a recommendation using the three symptoms, predicted disease, and predicted severity.

Logistic Regression was selected for all three stages following model comparisons during development.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Project Structure

```text
livestock-disease-prediction/
├── app.py
├── requirements.txt
├── livestock_disease_prediction_models.pkl
├── README.md
└── .gitignore
```

## Running the Application Locally

1. Clone this repository:

```bash
git clone https://github.com/ayobami4/AI-ML-Capstone-Project_TechCrush.git
```

2. Navigate into the project directory:

```bash
cd AI-ML-Capstone-Project_TechCrush
```

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Important Limitations

This application is an educational machine learning project and is not a clinically validated veterinary diagnostic system.

- Predictions are based on the patterns and labels in the dataset used for training.
- The dataset does not specify the measurement units for animal age and body temperature.
- Predicted disease confidence represents the model's confidence in its selected class, not the probability that the disease is present.
- Disease severity and management recommendations require independent veterinary assessment.
- The model's predictions and recommendations should not replace professional veterinary diagnosis or treatment.

Always consult a qualified veterinarian when an animal is unwell. Suspected anthrax, foot and mouth disease, or other serious or contagious conditions require appropriate veterinary attention and precautions.

## Disclaimer

Developed as an academic and practical machine learning project to demonstrate data preprocessing, model development, multi-stage prediction, and application deployment.