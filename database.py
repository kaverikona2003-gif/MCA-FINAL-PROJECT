import sqlite3

DB_PATH = r'c:\Users\user\Downloads\student performance (2)\student performance\student performance\student_data.db'

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

# Check which students are missing academic data
c.execute('''
    SELECT s.student_id, s.name 
    FROM students s 
    LEFT JOIN academic_data a ON s.student_id = a.student_id 
    WHERE a.student_id IS NULL
''')
missing_academic = c.fetchall()

# Check which students are missing family data
c.execute('''
    SELECT s.student_id, s.name 
    FROM students s 
    LEFT JOIN family_data f ON s.student_id = f.student_id 
    WHERE f.student_id IS NULL
''')
missing_family = c.fetchall()

print("=== Students Missing Academic Data ===")
for student in missing_academic:
    print(f"{student[0]} - {student[1]}")

print("\n=== Students Missing Family Data ===")
for student in missing_family:
    print(f"{student[0]} - {student[1]}")

print("\n=== Students Missing Both ===")
both_missing = set(s[0] for s in missing_academic) & set(s[0] for s in missing_family)
for student_id in both_missing:
    student = next(s for s in missing_academic if s[0] == student_id)
    print(f"{student[0]} - {student[1]}")

conn.close()
