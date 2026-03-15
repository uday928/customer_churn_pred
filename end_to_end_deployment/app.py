from flask import Flask, render_template, request
import numpy as np
import pickle
import json
import os

app = Flask(__name__)

def churn_prediction(tenure, citytier, warehousetohome, gender, hourspendonapp, numberofdeviceregistered, satisfactionscore, maritalstatus, numberofaddress, complain, orderamounthikefromlastyear, couponused, ordercount, daysincelastorder, cashbackamount):
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'churn_prediction_model.pkl')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    # Encode categorical variables (same encoding used during training)
    gender_map = {'male': 0, 'female': 1}
    maritalstatus_map = {'single': 0, 'married': 1, 'divorced': 2}
    
    gender_encoded = gender_map.get(gender.lower(), 0)
    maritalstatus_encoded = maritalstatus_map.get(maritalstatus.lower(), 0)
    
    # Add missing features with median/mode values from training data
    # Using mode (most common) values instead of 0 for better predictions
    preferredlogindevice = 1  # Phone is most common
    preferredpaymentmode = 1  # Debit Card is most common  
    preferedordercat = 2      # Mobile is most common
    
    input_array = np.array([[
        tenure, preferredlogindevice, citytier, warehousetohome, preferredpaymentmode,
        gender_encoded, hourspendonapp, numberofdeviceregistered, preferedordercat,
        satisfactionscore, maritalstatus_encoded, numberofaddress, complain, 
        orderamounthikefromlastyear, couponused, ordercount, daysincelastorder, cashbackamount
    ]])

    output_probab = model.predict_proba(input_array)[0][1]
    return round(output_probab, 4)

@app.route('/', methods=['GET', 'POST'])
def index_page():
    if request.method == 'POST':
        # Retrieve form data
        form_data = [
            request.form['Tenure'],
            request.form['Citytier'],
            request.form['Warehousetohome'],
            request.form['Gender'],
            request.form['Hourspendonapp'],
            request.form['Numberofdeviceregistered'],
            request.form['Satisfactionscore'],
            request.form['Maritalstatus'],
            request.form['Numberofaddress'],
            request.form['Complain'],
            request.form['Orderamounthikefromlastyear'],
            request.form['Couponused'],
            request.form['Ordercount'],
            request.form['Daysincelastorder'],
            request.form['Cashbackamount']
        ]

        # Convert form data to appropriate types
        form_data = [float(i) if i.replace('.','',1).isdigit() else i for i in form_data]

        # Get prediction
        output_probab = churn_prediction(*form_data)

        pred = "Exited" if output_probab > 0.4 else "Active"

        data = {
            'prediction': pred,
            'predict_probabality': output_probab
        }

        return render_template('result.html', data=data)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)