from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from functools import wraps
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

# Demo users (in production, use hashed passwords from database)
USERS = {
    'admin': 'admin123',
    'teacher': 'teacher123'
}

# Load models
model_dir = os.path.dirname(__file__)
scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
pca = joblib.load(os.path.join(model_dir, "pca.pkl"))
model = joblib.load(os.path.join(model_dir, "mlp_model.pkl"))

# Feature names (excluding G1, G2, G3)
FEATURE_NAMES = [
    'school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu',
    'Mjob', 'Fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
    'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet',
    'romantic', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences'
]

# Feature options for dropdowns
FEATURE_OPTIONS = {
    'school': ['GP', 'MS'],
    'sex': ['F', 'M'],
    'address': ['U', 'R'],
    'famsize': ['GT3', 'LE3'],
    'Pstatus': ['T', 'A'],
    'Mjob': ['at_home', 'health', 'other', 'services', 'teacher'],
    'Fjob': ['at_home', 'health', 'other', 'services', 'teacher'],
    'reason': ['course', 'home', 'other', 'reputation'],
    'guardian': ['father', 'mother', 'other'],
    'schoolsup': ['no', 'yes'],
    'famsup': ['no', 'yes'],
    'paid': ['no', 'yes'],
    'activities': ['no', 'yes'],
    'nursery': ['no', 'yes'],
    'higher': ['no', 'yes'],
    'internet': ['no', 'yes'],
    'romantic': ['no', 'yes']
}

# Numeric ranges
NUMERIC_RANGES = {
    'age': (15, 22),
    'Medu': (0, 4),
    'Fedu': (0, 4),
    'traveltime': (1, 4),
    'studytime': (1, 4),
    'failures': (0, 4),
    'famrel': (1, 5),
    'freetime': (1, 5),
    'goout': (1, 5),
    'Dalc': (1, 5),
    'Walc': (1, 5),
    'health': (1, 5),
    'absences': (0, 75),
    'G1': (0, 20),
    'G2': (0, 20)
}

# Login decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username in USERS and USERS[username] == password:
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for('index'))
        else:
            flash('Invalid credentials. Please try again.')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/')
@login_required
def index():
    return render_template('index.html', 
                         feature_options=FEATURE_OPTIONS, 
                         numeric_ranges=NUMERIC_RANGES,
                         feature_names=FEATURE_NAMES,
                         username=session.get('username'))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get 30 features from form
        features = []
        for feature in FEATURE_NAMES:
            value = request.form.get(feature)
            # Encode categorical features
            if feature in FEATURE_OPTIONS:
                value = FEATURE_OPTIONS[feature].index(value)
            features.append(float(value))
        
        # Get G1 and G2
        g1 = float(request.form.get('G1'))
        g2 = float(request.form.get('G2'))
        
        # Convert to numpy array
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Apply PCA
        features_pca = pca.transform(features_scaled)
        
        # Add G1 and G2
        g1_g2 = np.array([[g1, g2]])
        final_features = np.hstack((features_pca, g1_g2))
        
        # Predict
        prediction = model.predict(final_features)[0]
        
        # Clamp to valid grade range (0-20)
        prediction = max(0, min(20, prediction))
        
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'grade_category': get_grade_category(prediction)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def get_grade_category(grade):
    if grade >= 16:
        return "Excellent"
    elif grade >= 14:
        return "Good"
    elif grade >= 12:
        return "Satisfactory"
    elif grade >= 10:
        return "Pass"
    else:
        return "Fail"

if __name__ == '__main__':
    app.run(debug=True)
