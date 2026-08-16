# House Price Prediction

This project predicts the price of a house based on details like number of bedrooms, bathrooms, living area, location, house grade and other features.

I made this project to understand how machine learning can be used for a real-world problem like house price prediction.

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Matplotlib
* Joblib

## Machine Learning Model

I used a **Random Forest Regressor** to train the model.

The model achieved an **R² score of 0.8731 (87.31%)** on the test data.

## Project Files

* `main.py` → cleans the data, trains the model and checks its performance
* `predict.py` → takes house details from the user and predicts the price
* `house_price_model.pkl` → saved trained model
* `requirements.txt` → required Python libraries
* `data/` → contains the house price dataset

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the training file:

```bash
python main.py
```

Then run:

```bash
python predict.py
```

The program will ask for the house details and give an estimated house price.

## Model Performance

* MAE: 69,288.90
* RMSE: 133,705.64
* R² Score: 87.31%

## What I Learned

Through this project I learned how to:

* Load and check a dataset
* Handle basic data preprocessing
* Check correlations between features
* Split data into training and testing sets
* Train a regression model
* Evaluate the model using MAE, RMSE and R²
* Save and load a trained machine learning model
* Use the trained model to make predictions from user input