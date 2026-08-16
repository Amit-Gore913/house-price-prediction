import joblib
import pandas as pd

model = joblib.load("house_price_model.pkl")

print("Enter house details:")

bedrooms = float(input("Number of bedrooms: "))
bathrooms = float(input("Number of bathrooms: "))
living_area = float(input("Living area: "))
lot_area = float(input("Lot area: "))
floors = float(input("Number of floors: "))
waterfront = float(input("Waterfront present (0 or 1): "))
views = float(input("Number of views: "))
condition = float(input("Condition of the house: "))
grade = float(input("Grade of the house: "))
house_area = float(input("Area of the house excluding basement: "))
basement = float(input("Area of the basement: "))
built_year = float(input("Built Year: "))
renovation_year = float(input("Renovation Year: "))
postal_code = float(input("Postal Code: "))
latitude = float(input("Latitude: "))
longitude = float(input("Longitude: "))
living_renov = float(input("Living area renovated: "))
lot_renov = float(input("Lot area renovated: "))
schools = float(input("Number of schools nearby: "))
airport = float(input("Distance from airport: "))

data = pd.DataFrame([[
    42491, bedrooms, bathrooms, living_area, lot_area, floors,
    waterfront, views, condition, grade, house_area, basement,
    built_year, renovation_year, postal_code, latitude, longitude,
    living_renov, lot_renov, schools, airport
]], columns=[
    "Date", "number of bedrooms", "number of bathrooms", "living area",
    "lot area", "number of floors", "waterfront present", "number of views",
    "condition of the house", "grade of the house",
    "Area of the house(excluding basement)", "Area of the basement",
    "Built Year", "Renovation Year", "Postal Code", "Lattitude",
    "Longitude", "living_area_renov", "lot_area_renov",
    "Number of schools nearby", "Distance from the airport"
])

prediction = model.predict(data)

print("\nPredicted House Price: ${:,.2f}".format(prediction[0]))

import matplotlib.pyplot as plt

plt.bar(["Predicted Price"], [prediction[0]])
plt.ylabel("Price")
plt.title("House Price Prediction")
plt.show()