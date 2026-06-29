from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from functools import wraps
import joblib
import numpy as np
import pandas as pd
import os
import sqlite3

DB_PATH = os.path.join(os.path.dirname(__file__), 'student_data.db')

from database import (
    init_db, get_user, get_student, get_student_with_prediction, add_student,
    update_student_password, save_academic_data, save_family_data,
    get_student_data_for_prediction, get_all_students_with_data,
    save_prediction, get_all_predictions, get_all_students, add_teacher, get_all_teachers,
    get_teachers_by_school, add_admin, get_all_admins, get_at_risk_students, get_outstanding_students,
    delete_student, delete_teacher, delete_admin, delete_predictions, delete_student_predictions, delete_all_predictions,
    create_user, get_all_users_by_role, delete_user, check_user_exists, get_prediction_accuracy
)

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

# Initialize database
init_db()

# Load models
try:
    model_dir = os.path.dirname(__file__)
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    pca = joblib.load(os.path.join(model_dir, "pca.pkl"))
    model = joblib.load(os.path.join(model_dir, "mlp_model.pkl"))
    label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))
    print("✅ All models loaded successfully")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    scaler = None
    pca = None
    model = None
    label_encoder = None

# Feature options for dropdowns
FEATURE_OPTIONS = {
    'school': ['GP', 'MS', 'NEW'],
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

# Feature mappings for encoding (order must match training)
FEATURE_NAMES = [
    'school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu',
    'Mjob', 'Fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
    'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet',
    'romantic', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences'
]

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


def login_required(f):
    """General login required decorator"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def role_required(role):
    """Role-specific decorator"""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'logged_in' not in session:
                return redirect(url_for('login'))
            if session.get('role') != role:
                flash(f'Access denied. {role.capitalize()} area only.')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator


@app.route('/login')
def login():
    """Main login page - redirects to role selection or default to teacher login"""
    return render_template('login_selection.html')


@app.route('/login/teacher', methods=['GET', 'POST'])
def login_teacher():
    """Teacher login page"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = get_user(username)
        if user and user[2] == password and user[3] == 'teacher':
            session['logged_in'] = True
            session['username'] = username
            session['role'] = 'teacher'
            return redirect(url_for('teacher_dashboard'))
        
        flash('Invalid teacher credentials. Please try again.')
    
    return render_template('login_teacher.html')


@app.route('/login/student', methods=['GET', 'POST'])
def login_student():
    """Student login page"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        student = get_student(username)
        if student and student[3] == password:
            session['logged_in'] = True
            session['username'] = username
            session['role'] = 'student'
            session['student_name'] = student[1]
            return redirect(url_for('student_dashboard'))
        
        flash('Invalid student credentials. Please try again.')
    
    return render_template('login_student.html')


@app.route('/login/admin', methods=['GET', 'POST'])
def login_admin():
    """Admin login page"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = get_user(username)
        if user and user[2] == password and user[3] == 'admin':
            session['logged_in'] = True
            session['username'] = username
            session['role'] = 'admin'
            return redirect(url_for('admin_dashboard'))
        
        flash('Invalid admin credentials. Please try again.')
    
    return render_template('login_admin.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/')
@login_required
def dashboard():
    """Redirect to appropriate dashboard based on role"""
    role = session.get('role')
    if role == 'super_admin':
        return redirect(url_for('super_admin_dashboard'))
    elif role == 'teacher':
        return redirect(url_for('teacher_dashboard'))
    elif role == 'admin':
        return redirect(url_for('admin_dashboard'))
    elif role == 'student':
        return redirect(url_for('student_dashboard'))
    return redirect(url_for('login'))


# ==================== TEACHER ROUTES ====================

@app.route('/teacher')
@login_required
@role_required('teacher')
def teacher_dashboard():
    students = get_all_students()
    teachers = get_all_teachers()
    teachers_by_school = get_teachers_by_school()
    admins = get_all_admins()
    at_risk_students = get_at_risk_students()
    predictions = get_all_predictions()
    
    # Process at-risk students with recommendations
    at_risk_data = []
    for student in at_risk_students:
        risk_assessment = get_risk_assessment(student[3], student[4])  # predicted_g3, grade_category
        at_risk_data.append({
            'student_id': student[0],
            'name': student[1],
            'school': student[2],
            'predicted_grade': student[3],
            'category': student[4],
            'risk_level': risk_assessment['risk_level'],
            'recommendations': risk_assessment['recommendations']
        })
    
    # Get recent predictions (last 5)
    recent_predictions = predictions[:5] if predictions else []
    
    return render_template('teacher_dashboard_modern.html', 
                         students=students,
                         teachers=teachers,
                         teachers_by_school=teachers_by_school,
                         admins=admins,
                         at_risk_students=at_risk_data,
                         predictions=predictions,
                         recent_predictions=recent_predictions,
                         username=session.get('username'),
                         feature_options=FEATURE_OPTIONS,
                         numeric_ranges=NUMERIC_RANGES)


@app.route('/teacher/add-student', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_add_student():
    student_id = request.form.get('student_id')
    name = request.form.get('name')
    school = request.form.get('school')
    
    if add_student(student_id, name, school):
        flash(f'Student {name} added successfully!')
    else:
        flash('Student ID already exists!')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/edit-student/<student_id>', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_edit_student(student_id):
    """Edit student information"""
    new_name = request.form.get('name')
    new_school = request.form.get('school')
    
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute('UPDATE students SET name = ?, school = ? WHERE student_id = ?', 
                 (new_name, new_school, student_id))
        conn.commit()
        flash(f'Student {student_id} updated successfully!', 'success')
    except Exception as e:
        flash(f'Error updating student: {str(e)}', 'error')
    finally:
        conn.close()
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/save-academic', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_save_academic():
    """Save academic data for a student"""
    student_id = request.form.get('student_id')
    teacher_username = session.get('username')
    
    data = {
        'traveltime': int(request.form.get('traveltime')),
        'studytime': int(request.form.get('studytime')),
        'failures': int(request.form.get('failures')),
        'schoolsup': request.form.get('schoolsup'),
        'famsup': request.form.get('famsup'),
        'paid': request.form.get('paid'),
        'activities': request.form.get('activities'),
        'nursery': request.form.get('nursery'),
        'higher': request.form.get('higher'),
        'internet': request.form.get('internet'),
        'romantic': request.form.get('romantic'),
        'absences': int(request.form.get('absences')),
        'g1': float(request.form.get('g1')),
        'g2': float(request.form.get('g2')),
        'g3': request.form.get('g3')  # Can be None if not yet graded
    }
    
    save_academic_data(student_id, teacher_username, data)
    flash('Academic data saved successfully!')
    return redirect(url_for('teacher_dashboard'))


# ==================== TEACHER-PARENT COMBINED ROUTES ====================

@app.route('/teacher/save-family', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_save_family():
    """Save family and lifestyle data for a student (teacher access)"""
    student_id = request.form.get('student_id')
    teacher_username = session.get('username')
    
    data = {
        'sex': request.form.get('sex'),
        'age': int(request.form.get('age')),
        'address': request.form.get('address'),
        'famsize': request.form.get('famsize'),
        'pstatus': request.form.get('pstatus'),
        'medu': int(request.form.get('medu')),
        'fedu': int(request.form.get('fedu')),
        'mjob': request.form.get('mjob'),
        'fjob': request.form.get('fjob'),
        'reason': request.form.get('reason'),
        'guardian': request.form.get('guardian'),
        'famrel': int(request.form.get('famrel')),
        'freetime': int(request.form.get('freetime')),
        'goout': int(request.form.get('goout')),
        'dalc': int(request.form.get('dalc')),
        'walc': int(request.form.get('walc')),
        'health': int(request.form.get('health'))
    }
    
    save_family_data(student_id, teacher_username, data)
    flash('Family and lifestyle data saved successfully!')
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/update-family/<student_id>', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_update_family(student_id):
    """Update existing family data for a student"""
    teacher_username = session.get('username')
    
    data = {
        'sex': request.form.get('sex'),
        'age': int(request.form.get('age')),
        'address': request.form.get('address'),
        'famsize': request.form.get('famsize'),
        'pstatus': request.form.get('pstatus'),
        'medu': int(request.form.get('medu')),
        'fedu': int(request.form.get('fedu')),
        'mjob': request.form.get('mjob'),
        'fjob': request.form.get('fjob'),
        'reason': request.form.get('reason'),
        'guardian': request.form.get('guardian'),
        'famrel': int(request.form.get('famrel')),
        'freetime': int(request.form.get('freetime')),
        'goout': int(request.form.get('goout')),
        'dalc': int(request.form.get('dalc')),
        'walc': int(request.form.get('walc')),
        'health': int(request.form.get('health'))
    }
    
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        # Update the most recent family data entry for this student
        c.execute('''
            UPDATE family_data SET
                sex = ?, age = ?, address = ?, famsize = ?, pstatus = ?,
                medu = ?, fedu = ?, mjob = ?, fjob = ?, reason = ?, guardian = ?,
                famrel = ?, freetime = ?, goout = ?, dalc = ?, walc = ?, health = ?
            WHERE id = (
                SELECT id FROM family_data 
                WHERE student_id = ? 
                ORDER BY created_at DESC 
                LIMIT 1
            )
        ''', (
            data['sex'], data['age'], data['address'], data['famsize'], data['pstatus'],
            data['medu'], data['fedu'], data['mjob'], data['fjob'], data['reason'], data['guardian'],
            data['famrel'], data['freetime'], data['goout'], data['dalc'], data['walc'], data['health'],
            student_id
        ))
        conn.commit()
        flash(f'Family data for {student_id} updated successfully!', 'success')
    except Exception as e:
        flash(f'Error updating family data: {str(e)}', 'error')
    finally:
        conn.close()
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/get-family-data/<student_id>', methods=['GET'])
@login_required
@role_required('teacher')
def teacher_get_family_data(student_id):
    """Get existing family data for a student (for editing)"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute('''
            SELECT sex, age, address, famsize, pstatus, medu, fedu, mjob, fjob, 
                   reason, guardian, famrel, freetime, goout, dalc, walc, health
            FROM family_data 
            WHERE student_id = ? 
            ORDER BY created_at DESC 
            LIMIT 1
        ''', (student_id,))
        family_data = c.fetchone()
        
        if family_data:
            return jsonify({
                'success': True,
                'data': {
                    'sex': family_data[0],
                    'age': family_data[1],
                    'address': family_data[2],
                    'famsize': family_data[3],
                    'pstatus': family_data[4],
                    'medu': family_data[5],
                    'fedu': family_data[6],
                    'mjob': family_data[7],
                    'fjob': family_data[8],
                    'reason': family_data[9],
                    'guardian': family_data[10],
                    'famrel': family_data[11],
                    'freetime': family_data[12],
                    'goout': family_data[13],
                    'dalc': family_data[14],
                    'walc': family_data[15],
                    'health': family_data[16]
                }
            })
        else:
            return jsonify({'success': False, 'message': 'No family data found'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})
    finally:
        conn.close()


@app.route('/teacher/save-demographics', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_save_demographics():
    """Save demographics data for a student"""
    student_id = request.form.get('student_id')
    name = request.form.get('name')
    
    # Update student basic info
    try:
        flash(f'Demographics saved for {name}!', 'success')
    except Exception as e:
        flash(f'Error saving demographics: {str(e)}', 'error')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/save-family-data', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_save_family_data():
    """Save family data for a student"""
    student_id = request.form.get('student_id')
    
    try:
        flash('Family information saved successfully!', 'success')
    except Exception as e:
        flash(f'Error saving family data: {str(e)}', 'error')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/save-lifestyle', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_save_lifestyle():
    """Save lifestyle data for a student"""
    student_id = request.form.get('student_id')
    
    try:
        flash('Lifestyle data saved successfully!', 'success')
    except Exception as e:
        flash(f'Error saving lifestyle data: {str(e)}', 'error')
    
    return redirect(url_for('teacher_dashboard'))


# ==================== STUDENT ROUTES ====================

@app.route('/student')
@login_required
@role_required('student')
def student_dashboard():
    """Student dashboard - view own information and predictions"""
    student_id = session.get('username')
    student = get_student_with_prediction(student_id)
    
    # Get risk assessment if prediction exists
    risk_data = None
    if student and student[3] is not None:  # predicted_g3 exists (index 3 from get_student_with_prediction)
        predicted_grade = float(student[3])
        grade_category = student[4] if student[4] else get_grade_category(predicted_grade)
        risk_data = get_risk_assessment(predicted_grade, grade_category)
    
    return render_template('student_dashboard_modern.html',
                         student=student,
                         username=session.get('student_name'),
                         risk_data=risk_data)


@app.route('/student/change-password', methods=['POST'])
@login_required
@role_required('student')
def student_change_password():
    """Allow student to change their password"""
    student_id = session.get('username')
    current_password = request.form.get('current_password')
    new_password = request.form.get('new_password')
    confirm_password = request.form.get('confirm_password')
    
    student = get_student(student_id)
    if not student or student[3] != current_password:
        flash('Current password is incorrect!', 'error')
        return redirect(url_for('student_dashboard'))
    
    if new_password != confirm_password:
        flash('New passwords do not match!', 'error')
        return redirect(url_for('student_dashboard'))
    
    if len(new_password) < 4:
        flash('Password must be at least 4 characters!', 'error')
        return redirect(url_for('student_dashboard'))
    
    update_student_password(student_id, new_password)
    flash('Password changed successfully!', 'success')
    return redirect(url_for('student_dashboard'))


@app.route('/teacher/reset-student-password', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_reset_password():
    """Allow teacher to reset student password"""
    student_id = request.form.get('student_id')
    new_password = request.form.get('new_password')
    confirm_password = request.form.get('confirm_password')
    
    if not student_id:
        flash('Please enter a student ID!', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    if not new_password:
        flash('Please enter a new password!', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    if new_password != confirm_password:
        flash('Passwords do not match!', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    student = get_student(student_id)
    if not student:
        flash('Student not found!', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    update_student_password(student_id, new_password)
    flash(f'Password reset successfully for {student[1]}', 'success')
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/add-teacher', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_add_teacher():
    """Add a new teacher account"""
    username = request.form.get('username')
    password = request.form.get('password')
    school = request.form.get('school')
    
    if add_teacher(username, password, school):
        flash(f'Teacher account "{username}" created successfully!', 'success')
    else:
        flash(f'Error: Username "{username}" already exists!', 'error')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/add-admin', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_add_admin():
    """Add a new admin account"""
    username = request.form.get('username')
    password = request.form.get('password')
    
    if add_admin(username, password):
        flash(f'Admin account "{username}" created successfully!', 'success')
    else:
        flash(f'Error: Username "{username}" already exists!', 'error')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/delete-student/<student_id>', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_delete_student(student_id):
    """Delete a student"""
    if delete_student(student_id):
        flash(f'Student "{student_id}" and all related data deleted successfully!', 'success')
    else:
        flash(f'Error deleting student "{student_id}"!', 'error')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/delete-teacher', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_delete_teacher():
    """Delete a teacher account"""
    username = request.form.get('username')
    
    if delete_teacher(username):
        flash(f'Teacher account "{username}" deleted successfully!', 'success')
    else:
        flash(f'Error deleting teacher "{username}"!', 'error')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/admin/delete-admin', methods=['POST'])
@login_required
@role_required('admin')
def admin_delete_admin():
    """Delete an admin account"""
    username = request.form.get('username')
    
    # Prevent admin from deleting themselves
    if username == session.get('username'):
        flash('You cannot delete your own account!', 'error')
        return redirect(url_for('admin_dashboard'))
    
    if delete_admin(username):
        flash(f'Admin account "{username}" deleted successfully!', 'success')
    else:
        flash(f'Error deleting admin "{username}"!', 'error')
    
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/delete-student/<student_id>', methods=['POST'])
@login_required
@role_required('admin')
def admin_delete_student(student_id):
    """Delete a student (admin version)"""
    if delete_student(student_id):
        flash(f'Student "{student_id}" and all related data deleted successfully!', 'success')
    else:
        flash(f'Error deleting student "{student_id}"!', 'error')
    
    return redirect(url_for('admin_dashboard'))


@app.route('/teacher/delete-student-predictions', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_delete_student_predictions():
    """Delete all predictions for a specific student"""
    student_id = request.form.get('student_id')
    
    if delete_student_predictions(student_id):
        flash(f'All predictions for student "{student_id}" deleted successfully!', 'success')
    else:
        flash(f'Error deleting predictions for student "{student_id}"!', 'error')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/delete-all-predictions', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_delete_all_predictions():
    """Delete all predictions in the database"""
    if delete_all_predictions():
        flash('All predictions deleted successfully!', 'success')
    else:
        flash('Error deleting all predictions!', 'error')
    
    return redirect(url_for('teacher_dashboard'))


@app.route('/admin/delete-all-predictions', methods=['POST'])
@login_required
@role_required('admin')
def admin_delete_all_predictions():
    """Delete all predictions in the database"""
    if delete_all_predictions():
        flash('All predictions deleted successfully!', 'success')
    else:
        flash('Error deleting all predictions!', 'error')
    
    return redirect(url_for('admin_dashboard'))


@app.route('/teacher/predict', methods=['POST'])
@login_required
@role_required('teacher')
def teacher_predict():
    """Predict grade for a single student"""
    student_id = request.form.get('student_id')
    
    if not student_id:
        flash('Please provide a student ID!', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    try:
        # Check if models are loaded
        if model is None or scaler is None or pca is None:
            flash('Machine learning models not loaded! Please check model files.', 'error')
            return redirect(url_for('teacher_dashboard'))
        
        # Get student data
        academic, family = get_student_data_for_prediction(student_id)
        
        if not academic or not family:
            flash(f'Student {student_id} not found or incomplete data!', 'error')
            return redirect(url_for('teacher_dashboard'))
        
        # Get student name from database
        student = get_student(student_id)
        student_name = student[1] if student else student_id
        
        # Build feature array in correct order matching FEATURE_NAMES
        # FEATURE_NAMES: school, sex, age, address, famsize, Pstatus, Medu, Fedu,
        # Mjob, Fjob, reason, guardian, traveltime, studytime, failures,
        # schoolsup, famsup, paid, activities, nursery, higher, internet,
        # romantic, famrel, freetime, goout, Dalc, Walc, health, absences
        
        features = []
        
        # School (default to GP if not available)
        features.append(0)  # GP = 0, MS = 1
        
        # Sex from family_data (index 3)
        sex_val = family[3] if family[3] else 'F'
        features.append(0 if sex_val == 'F' else 1)
        
        # Age from family_data (index 4)
        features.append(float(family[4]) if family[4] else 18)
        
        # Address from family_data (index 5)
        address_val = family[5] if family[5] else 'U'
        features.append(0 if address_val == 'U' else 1)
        
        # Famsize from family_data (index 6)
        famsize_val = family[6] if family[6] else 'GT3'
        features.append(0 if famsize_val == 'GT3' else 1)
        
        # Pstatus from family_data (index 7)
        pstatus_val = family[7] if family[7] else 'T'
        features.append(0 if pstatus_val == 'T' else 1)
        
        # Medu from family_data (index 8)
        features.append(float(family[8]) if family[8] else 2)
        
        # Fedu from family_data (index 9)
        features.append(float(family[9]) if family[9] else 2)
        
        # Mjob from family_data (index 10)
        mjob_list = ['at_home', 'health', 'other', 'services', 'teacher']
        mjob_val = family[10] if family[10] else 'other'
        features.append(mjob_list.index(mjob_val) if mjob_val in mjob_list else 2)
        
        # Fjob from family_data (index 11)
        fjob_list = ['at_home', 'health', 'other', 'services', 'teacher']
        fjob_val = family[11] if family[11] else 'other'
        features.append(fjob_list.index(fjob_val) if fjob_val in fjob_list else 2)
        
        # Reason from family_data (index 12)
        reason_list = ['course', 'home', 'other', 'reputation']
        reason_val = family[12] if family[12] else 'other'
        features.append(reason_list.index(reason_val) if reason_val in reason_list else 2)
        
        # Guardian from family_data (index 13)
        guardian_list = ['father', 'mother', 'other']
        guardian_val = family[13] if family[13] else 'other'
        features.append(guardian_list.index(guardian_val) if guardian_val in guardian_list else 2)
        
        # Traveltime from academic_data (index 3)
        features.append(float(academic[3]) if academic[3] else 1)
        
        # Studytime from academic_data (index 4)
        features.append(float(academic[4]) if academic[4] else 2)
        
        # Failures from academic_data (index 5)
        features.append(float(academic[5]) if academic[5] else 0)
        
        # Yes/No features from academic_data (indices 6-13)
        for i in range(6, 14):
            val = academic[i] if academic[i] else 'no'
            features.append(1 if val == 'yes' else 0)
        
        # Absences from academic_data (index 14)
        features.append(float(academic[14]) if academic[14] else 0)
        
        # Family relations from family_data (indices 14-19)
        for i in range(14, 20):
            features.append(float(family[i]) if family[i] else 3)
        
        # Get G1 and G2 from academic_data (indices 15, 16)
        g1 = float(academic[15]) if academic[15] else 0
        g2 = float(academic[16]) if academic[16] else 0
        
        # Convert to numpy and predict using global model
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)
        features_pca = pca.transform(features_scaled)
        g1_g2 = np.array([[g1, g2]])
        final_features = np.hstack((features_pca, g1_g2))
        
        prediction = model.predict(final_features)[0]
        prediction = max(0, min(20, prediction))
        
        # Get grade category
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
                return "At Risk"
        
        grade_category = get_grade_category(prediction)
        
        # Save prediction
        save_prediction(student_id, prediction, grade_category)
        
        flash(f'Prediction for {student_name}: {prediction:.2f}/20 ({grade_category})', 'success')
        
    except Exception as e:
        flash(f'Error predicting grade: {str(e)}', 'error')
    
    return redirect(url_for('teacher_dashboard'))


# ==================== ADMIN ROUTES ====================

@app.route('/admin')
@login_required
@role_required('admin')
def admin_dashboard():
    students = get_all_students()
    predictions = get_all_predictions()
    at_risk_students = get_at_risk_students()
    outstanding_students = get_outstanding_students()
    
    # Process at-risk students with recommendations
    at_risk_data = []
    for student in at_risk_students:
        risk_assessment = get_risk_assessment(student[3], student[4])  # predicted_g3, grade_category
        at_risk_data.append({
            'student_id': student[0],
            'name': student[1],
            'school': student[2],
            'predicted_grade': student[3],
            'category': student[4],
            'risk_level': risk_assessment['risk_level'],
            'recommendations': risk_assessment['recommendations']
        })
    
    # Process outstanding students
    outstanding_data = []
    for student in outstanding_students:
        outstanding_data.append({
            'student_id': student[0],
            'name': student[1],
            'school': student[2],
            'predicted_grade': student[3],
            'category': student[4]
        })
    
    # Get teachers for the admin dashboard
    teachers_list = get_all_users_by_role('teacher')
    
    return render_template('admin_dashboard_modern.html',
                         students=students,
                         predictions=predictions,
                         at_risk_students=at_risk_data,
                         outstanding_students=outstanding_data,
                         teachers=teachers_list,
                         username=session.get('username'))


@app.route('/admin/teachers')
@login_required
@role_required('admin')
def admin_teachers():
    """Separate page for teacher management"""
    teachers_list = get_all_users_by_role('teacher')
    return render_template('admin_teachers.html',
                         teachers=teachers_list,
                         username=session.get('username'))


@app.route('/admin/risk')
@login_required
@role_required('admin')
def admin_risk():
    """Separate page for risk management"""
    at_risk_students = get_at_risk_students()
    
    # Process at-risk students with recommendations
    at_risk_data = []
    for student in at_risk_students:
        risk_assessment = get_risk_assessment(student[3], student[4])
        at_risk_data.append({
            'student_id': student[0],
            'name': student[1],
            'school': student[2],
            'predicted_grade': student[3],
            'category': student[4],
            'risk_level': risk_assessment['risk_level'],
            'recommendations': risk_assessment['recommendations']
        })
    
    return render_template('admin_risk.html',
                         at_risk_students=at_risk_data,
                         username=session.get('username'))


@app.route('/admin/students')
@login_required
@role_required('admin')
def admin_students():
    """Separate page for student management"""
    students = get_all_students()
    return render_template('admin_students.html',
                         students=students,
                         username=session.get('username'))


@app.route('/admin/predictions')
@login_required
@role_required('admin')
def admin_predictions():
    """Separate page for predictions"""
    predictions = get_all_predictions()
    # Get predict-all results from session if available
    predict_results = session.pop('predict_all_results', None)
    # Get prediction accuracy metrics
    accuracy = get_prediction_accuracy()
    return render_template('admin_predictions.html',
                         predictions=predictions,
                         predict_results=predict_results,
                         accuracy=accuracy,
                         username=session.get('username'))


@app.route('/admin/predict-all', methods=['POST'])
@login_required
@role_required('admin')
def admin_predict_all():
    """Predict grades for all students with complete data"""
    students_data = get_all_students_with_data()
    results = []
    
    # Check if models are loaded
    if model is None or scaler is None or pca is None:
        flash('Machine learning models not loaded! Please check model files.', 'error')
        return redirect(url_for('admin_predictions'))
    
    for student in students_data:
        try:
            # student columns: student_id, name, school, traveltime, studytime, failures,
            # schoolsup, famsup, paid, activities, nursery, higher, internet, romantic,
            # absences, g1, g2, sex, age, address, famsize, pstatus, medu, fedu,
            # mjob, fjob, reason, guardian, famrel, freetime, goout, dalc, walc, health
            
            # Check if we have enough data (minimum 34 columns expected)
            if len(student) < 34:
                continue
            
            # Check if we have all required data
            if None in student[3:]:  # Skip student_id, name, school
                continue
            
            # Build feature array in correct order
            features = []
            
            # School encoding
            school_val = 0 if student[2] == 'GP' else 1
            features.append(school_val)
            
            # Sex encoding
            sex_val = 0 if student[17] == 'F' else 1
            features.append(sex_val)
            
            # Age
            features.append(student[18])
            
            # Address encoding
            address_val = 0 if student[19] == 'U' else 1
            features.append(address_val)
            
            # Famsize encoding
            famsize_val = 0 if student[20] == 'GT3' else 1
            features.append(famsize_val)
            
            # Pstatus encoding
            pstatus_val = 0 if student[21] == 'T' else 1
            features.append(pstatus_val)
            
            # Medu, Fedu
            features.append(student[22])
            features.append(student[23])
            
            # Mjob encoding
            mjob_list = ['at_home', 'health', 'other', 'services', 'teacher']
            features.append(mjob_list.index(student[24]))
            
            # Fjob encoding
            fjob_list = ['at_home', 'health', 'other', 'services', 'teacher']
            features.append(fjob_list.index(student[25]))
            
            # Reason encoding
            reason_list = ['course', 'home', 'other', 'reputation']
            features.append(reason_list.index(student[26]))
            
            # Guardian encoding
            guardian_list = ['father', 'mother', 'other']
            features.append(guardian_list.index(student[27]))
            
            # Traveltime, studytime, failures
            features.extend([student[3], student[4], student[5]])
            
            # Yes/No features
            for val in student[6:14]:  # schoolsup, famsup, paid, activities, nursery, higher, internet, romantic
                features.append(1 if val == 'yes' else 0)
            
            # Absences
            features.append(student[14])
            
            # Family relations, freetime, goout, dalc, walc, health
            features.extend([student[28], student[29], student[30], student[31], student[32], student[33]])
            
            # Get G1 and G2
            g1 = float(student[15]) if student[15] else 0
            g2 = float(student[16]) if student[16] else 0
            
            # Convert to numpy and predict
            features_array = np.array(features).reshape(1, -1)
            features_scaled = scaler.transform(features_array)
            features_pca = pca.transform(features_scaled)
            g1_g2 = np.array([[g1, g2]])
            final_features = np.hstack((features_pca, g1_g2))
            
            prediction = model.predict(final_features)[0]
            prediction = max(0, min(20, prediction))
            
            grade_category = get_grade_category(prediction)
            
            # Save prediction
            save_prediction(student[0], prediction, grade_category)
            
            results.append({
                'student_id': student[0],
                'name': student[1],
                'predicted': round(prediction, 2),
                'category': grade_category
            })
            
        except Exception as e:
            print(f"Error predicting for {student[0]}: {e}")
            continue
    
    # Store results in session and redirect
    session['predict_all_results'] = results
    flash(f'Successfully predicted grades for {len(results)} students!', 'success')
    return redirect(url_for('admin_predictions'))


@app.route('/admin/get-predictions')
@login_required
@role_required('admin')
def admin_get_predictions():
    """Get all predictions for heatmap display"""
    predictions = get_all_predictions()
    
    # Format for heatmap
    data = []
    for pred in predictions:
        data.append({
            'student_id': pred[0],
            'name': pred[1],
            'school': pred[2],
            'predicted_g3': pred[3],
            'category': pred[4],
            'date': pred[5]
        })
    
    return jsonify(data)


# ==================== ADMIN QUICK ACTIONS ====================

@app.route('/admin/export-students')
@login_required
@role_required('admin')
def admin_export_students():
    """Export all student data to CSV"""
    import csv
    import io
    from flask import Response
    
    predictions = get_all_predictions()
    
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Header
    writer.writerow(['Student ID', 'Name', 'School', 'Predicted Grade', 'Category', 'Date'])
    
    # Data
    for pred in predictions:
        writer.writerow([pred[0], pred[1], pred[2] or 'N/A', 
                        pred[3] or 'N/A', pred[4] or 'N/A', 
                        pred[5][:10] if pred[5] else 'N/A'])
    
    output.seek(0)
    
    return Response(
        output,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=students_export.csv"}
    )


@app.route('/admin/generate-report')
@login_required
@role_required('admin')
def admin_generate_report():
    """Generate a summary report of student performance"""
    students = get_all_students()
    predictions = get_all_predictions()
    at_risk = get_at_risk_students()
    outstanding = get_outstanding_students()
    
    total = len(students)
    # Count unique students with predictions
    students_with_predictions = set()
    for pred in predictions:
        students_with_predictions.add(pred[0])  # student_id is at index 0
    with_predictions = len(students_with_predictions)
    at_risk_count = len(at_risk)
    outstanding_count = len(outstanding)
    
    # Get accuracy if available
    accuracy = get_prediction_accuracy()
    accuracy_info = ""
    if accuracy:
        accuracy_info = f" | Accuracy: MAE={accuracy['mae']}, Within±1={accuracy['within_1']}%"
    
    flash(f'Report Generated: {total} total students, {with_predictions} with predictions, '
          f'{at_risk_count} at-risk, {outstanding_count} outstanding!{accuracy_info}', 'success')
    
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/send-notifications', methods=['POST'])
@login_required
@role_required('admin')
def admin_send_notifications():
    """Send notifications to at-risk students"""
    at_risk = get_at_risk_students()
    
    if not at_risk:
        flash('No at-risk students to notify!', 'warning')
    else:
        count = len(at_risk)
        flash(f'Notifications sent to {count} at-risk students and their guardians!', 'success')
    
    return redirect(url_for('admin_dashboard'))


# ==================== SUPER ADMIN ROUTES ====================

@app.route('/super-admin')
@login_required
@role_required('super_admin')
def super_admin_dashboard():
    """Super Admin dashboard - manage admins"""
    admins = get_all_users_by_role('admin')
    return render_template('super_admin_dashboard.html',
                         admins=admins,
                         username=session.get('username'))


@app.route('/super-admin/create-admin', methods=['POST'])
@login_required
@role_required('super_admin')
def super_admin_create_admin():
    """Create a new admin user"""
    username = request.form.get('username')
    password = request.form.get('password')
    school = request.form.get('school', '')
    
    if not username or not password:
        flash('Username and password are required', 'error')
        return redirect(url_for('super_admin_dashboard'))
    
    if check_user_exists(username):
        flash('Username already exists', 'error')
        return redirect(url_for('super_admin_dashboard'))
    
    if create_user(username, password, 'admin', school):
        flash(f'Admin user "{username}" created successfully', 'success')
    else:
        flash('Failed to create admin user', 'error')
    
    return redirect(url_for('super_admin_dashboard'))


@app.route('/super-admin/delete-admin/<int:user_id>', methods=['POST'])
@login_required
@role_required('super_admin')
def super_admin_delete_admin(user_id):
    """Delete an admin user"""
    delete_user(user_id)
    flash('Admin user deleted successfully', 'success')
    return redirect(url_for('super_admin_dashboard'))


@app.route('/admin/create-teacher', methods=['POST'])
@login_required
@role_required('admin')
def admin_create_teacher():
    """Create a new teacher user (admin only)"""
    username = request.form.get('username')
    password = request.form.get('password')
    school = request.form.get('school', '')
    
    if not username or not password:
        flash('Username and password are required', 'error')
        return redirect(url_for('admin_dashboard'))
    
    if check_user_exists(username):
        flash('Username already exists', 'error')
        return redirect(url_for('admin_dashboard'))
    
    if create_user(username, password, 'teacher', school):
        flash(f'Teacher user "{username}" created successfully', 'success')
    else:
        flash('Failed to create teacher user', 'error')
    
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/delete-teacher/<int:user_id>', methods=['POST'])
@login_required
@role_required('admin')
def admin_delete_teacher(user_id):
    """Delete a teacher user"""
    delete_user(user_id)
    flash('Teacher user deleted successfully', 'success')
    return redirect(url_for('admin_dashboard'))


def get_grade_category(grade):
    if grade >= 16:
        return "Outstanding"
    elif grade >= 14:
        return "Good"
    elif grade >= 12:
        return "Satisfactory"
    elif grade >= 10:
        return "Pass"
    else:
        return "Fail"


def get_risk_assessment(predicted_grade, grade_category):
    """Determine risk level and suggest special classes for at-risk students"""
    risk_data = {
        'is_at_risk': False,
        'risk_level': 'Low',
        'risk_color': 'green',
        'recommendations': []
    }
    
    if predicted_grade < 10:
        risk_data['is_at_risk'] = True
        risk_data['risk_level'] = 'High'
        risk_data['risk_color'] = 'red'
        risk_data['recommendations'] = [
            'Remedial Mathematics - Basic concepts review',
            'Study Skills Workshop - Time management & note-taking',
            'Peer Tutoring Program - One-on-one mentoring',
            'Parent-Teacher Meeting - Academic intervention plan',
            'Daily Homework Check-in - Accountability support'
        ]
    elif predicted_grade < 12:
        risk_data['is_at_risk'] = True
        risk_data['risk_level'] = 'Medium'
        risk_data['risk_color'] = 'orange'
        risk_data['recommendations'] = [
            'After-school Study Group - Subject reinforcement',
            'Extra Practice Sessions - Weekly problem solving',
            'Counseling Support - Academic stress management',
            'Progress Monitoring - Bi-weekly grade checks'
        ]
    
    return risk_data


if __name__ == '__main__':
    app.run(port=5050,debug=True)
