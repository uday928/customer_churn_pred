# Customer Churn Prediction Application

**Author:** Uday Gandhi

## Overview
A machine learning web application that predicts customer churn probability based on customer behavior and demographics.

## Features
- Real-time churn prediction
- Interactive web interface
- Probability scoring
- User-friendly form inputs

## Tech Stack
- **Backend:** Flask (Python)
- **ML Model:** Scikit-learn
- **Frontend:** HTML, CSS, Bootstrap
- **Deployment:** Gunicorn

## Model Inputs
- Tenure
- City Tier
- Warehouse to Home Distance
- Gender
- Hours Spent on App
- Number of Devices Registered
- Satisfaction Score
- Marital Status
- Number of Addresses
- Complaints
- Order Amount Hike
- Coupons Used
- Order Count
- Days Since Last Order
- Cashback Amount

## Installation

```bash
pip install -r requirements.txt
python app.py
```

Access at: `http://localhost:5000`

## Deployment
Ready for deployment on Render, AWS, or Docker. See Procfile and Dockerfile for configuration.

## Project Structure
```
├── app.py                 # Flask application
├── models/                # Trained ML model
├── templates/             # HTML templates
├── static/                # CSS and images
├── requirements.txt       # Dependencies
├── Procfile              # Deployment config
└── Dockerfile            # Container config
```

## License
© 2026 Uday Gandhi
