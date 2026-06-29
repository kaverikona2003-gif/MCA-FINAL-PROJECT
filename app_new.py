import sqlite3
import random
from datetime import datetime

DB_PATH = r'c:\Users\user\Downloads\student performance (2)\student performance\student performance\student_data.db'

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

# Sample data for students
students_data = {
    'S002': {'name': 'raju', 'school': 'GP'},
    'e003': {'name': 'rajesh', 'school': 'MS'},
    'S023': {'name': 'dinesh', 'school': 'GP'},
    'S012': {'name': 'raju', 'school': 'GP'},
    's020': {'name': 'ramaya', 'school': 'NEW'},
    'S025': {'name': 'ravi teja', 'school': 'GP'},
    '201': {'name': 'rajesh', 'school': 'MS'}
}

# Add academic data for students missing it
academic_missing = ['S002', 'S023', 's020']
for student_id in academic_missing:
    student = students_data.get(student_id, {})
    if student:
        c.execute('''
            INSERT INTO academic_data (
                student_id, teacher_username, traveltime, studytime, failures,
                schoolsup, famsup, paid, activities, nursery, higher, internet, romantic,
                absences, g1_grade, g2_grade, g3_grade
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            student_id, 'teacher1',
            random.randint(1, 4),  # traveltime
            random.randint(1, 4),  # studytime
            random.randint(0, 3),   # failures
            random.choice(['yes', 'no']),  # schoolsup
            random.choice(['yes', 'no']),  # famsup
            random.choice(['yes', 'no']),  # paid
            random.choice(['yes', 'no']),  # activities
            random.choice(['yes', 'no']),  # nursery
            random.choice(['yes', 'no']),  # higher
            random.choice(['yes', 'no']),  # internet
            random.choice(['yes', 'no']),  # romantic
            random.randint(0, 20),  # absences
            round(random.uniform(8, 15), 1),  # g1
            round(random.uniform(8, 15), 1),  # g2
            None  # g3 (to be predicted)
        ))
        print(f"Added academic data for {student_id}")

# Add family data for students missing it
family_missing = ['S002', 'e003', 'S023', 'S012', 's020', 'S025', '201']
for student_id in family_missing:
    student = students_data.get(student_id, {})
    if student:
        c.execute('''
            INSERT INTO family_data (
                student_id, parent_username, sex, age, address, famsize, pstatus,
                medu, fedu, mjob, fjob, reason, guardian,
                famrel, freetime, goout, dalc, walc, health
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            student_id, 'parent1',
            random.choice(['M', 'F']),  # sex
            random.randint(15, 20),    # age
            random.choice(['U', 'R']),  # address
            random.choice(['GT3', 'LE3']),  # famsize
            random.choice(['T', 'A']),  # pstatus
            random.randint(0, 4),       # medu
            random.randint(0, 4),       # fedu
            random.choice(['at_home', 'health', 'other', 'services', 'teacher']),  # mjob
            random.choice(['at_home', 'health', 'other', 'services', 'teacher']),  # fjob
            random.choice(['course', 'home', 'other', 'reputation']),  # reason
            random.choice(['father', 'mother', 'other']),  # guardian
            random.randint(1, 5),       # famrel
            random.randint(1, 5),       # freetime
            random.randint(1, 5),       # goout
            random.randint(1, 5),       # dalc
            random.randint(1, 5),       # walc
            random.randint(1, 5)        # health
        ))
        print(f"Added family data for {student_id}")

conn.commit()
conn.close()
print("\n✅ All missing data added successfully!")
