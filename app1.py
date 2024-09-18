import streamlit as st
import pickle
from PIL import Image

def main():
    st.title(":rainbow[Hotel Reservation]")
    image = Image.open('Hotel.jpg')
    st.image(image, width=800)

    # Collecting inputs from users with appropriate widgets
    no_of_adults = st.number_input("Number of Adults", min_value=1, max_value=10, step=1, value=1)

    no_of_children = st.number_input("Number of Children", min_value=0, max_value=5, step=1, value=0)

    no_of_weekend_nights = st.number_input("Number of Weekend Nights", min_value=0, max_value=7, step=1, value=0)

    no_of_week_nights = st.number_input("Number of Week Nights", min_value=0, max_value=10, step=1, value=0)

    required_car_parking_space = st.checkbox("Require Car Parking Space")

    room_type_reserved = st.selectbox("Room Type Reserved", ["Single", "Double", "Suite", "Family", "Deluxe"])

    lead_time = st.slider("Lead Time (days)", min_value=0, max_value=365, value=0)

    arrival_year = st.selectbox("Arrival Year", [2017,2018])

    arrival_month = st.selectbox("Arrival Month", list(range(1, 13)))

    arrival_date = st.selectbox("Arrival Date", list(range(1, 32)))

    repeated_guest = st.radio("Repeated Guest", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    no_of_previous_cancellations = st.number_input("Number of Previous Cancellations", min_value=0, max_value=11, step=1, value=0)

    no_of_previous_bookings_not_canceled = st.number_input("Number of Previous Bookings Not Canceled", min_value=0, max_value=10, step=1, value=0)

    avg_price_per_room = st.number_input("Average Price per Room", min_value=0.0, max_value=1000.0, step=0.01, value=0.0)

    no_of_special_requests = st.number_input("Number of Special Requests", min_value=0, max_value=5, step=1, value=0)

    booking_status = st.radio("Booking Status", ["Confirmed", "Checked In", "Canceled"], format_func=lambda x: x)

    meal_plan = st.radio("Meal Plan", ["Meal Plan 1", "Not Selected", "Meal Plan 2"], format_func=lambda x: x)

    # Encoding categorical variables and preparing features for prediction
    required_car_parking_space = 1 if required_car_parking_space else 0
    room_type_reserved_encoded = {"Single": 0, "Double": 1, "Suite": 2, "Family": 3, "Deluxe": 4}[room_type_reserved]
    meal_plan_encoded = {"Meal Plan 1": [1, 0, 0], "Not Selected": [0, 1, 0], "Meal Plan 2": [0, 0, 1]}[meal_plan]
    booking_status_encoded = {"Confirmed": 0, "Checked In": 1, "Canceled": 2}[booking_status]

    features = [
        no_of_adults,
        no_of_children,
        no_of_weekend_nights,
        no_of_week_nights,
        required_car_parking_space,
        room_type_reserved_encoded,
        lead_time,
        arrival_year,
        arrival_month,
        arrival_date,
        repeated_guest,
        no_of_previous_cancellations,
        no_of_previous_bookings_not_canceled,
        avg_price_per_room,
        no_of_special_requests,
        booking_status_encoded,
        *meal_plan_encoded
    ]

    # Loading the model and scaler
    mod = pickle.load(open('mod.sav', 'rb'))
    sd = pickle.load(open('sd.sav', 'rb'))

    # Prediction button
    pred = st.button('PREDICT')

    if pred:
        # Making predictions
        prediction = mod.predict(sd.transform([features]))

        if prediction == 0:
            st.success("Not Canceled")
        else:
            st.error("Canceled")

main()
