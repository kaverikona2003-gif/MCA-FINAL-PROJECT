import sqlite3

DB_PATH = r'c:\Users\user\Downloads\student performance (2)\student performance\student performance\student_data.db'

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

# Get the latest prediction for each student
c.execute('''
    SELECT student_id, MAX(id) as latest_id
    FROM predictions
    GROUP BY student_id
''')
latest_predictions = c.fetchall()

print(f"Keeping {len(latest_predictions)} latest predictions (one per student)")

# Delete all predictions except the latest ones
if latest_predictions:
    latest_ids = [str(p[1]) for p in latest_predictions]
    
    # Delete all predictions that are not in the latest list
    c.execute(f'''
        DELETE FROM predictions
        WHERE id NOT IN ({','.join(latest_ids)})
    ''')
    
    deleted_count = c.rowcount
    print(f"Deleted {deleted_count} duplicate predictions")
else:
    print("No predictions to clean")

conn.commit()

# Verify the cleanup
c.execute('SELECT COUNT(*) FROM predictions')
total = c.fetchone()[0]
c.execute('SELECT COUNT(DISTINCT student_id) FROM predictions')
unique = c.fetchone()[0]

print(f"\nAfter cleanup:")
print(f"Total prediction records: {total}")
print(f"Unique students with predictions: {unique}")

conn.close()
print("\n✅ Prediction cleanup complete!")
