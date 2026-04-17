from flask import Flask, request, render_template
import pandas as pd
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Train model
data = pd.read_csv("data.csv")
X = data[['hours', 'attendance', 'previous_marks']]
y = data['result']
model = LogisticRegression()
model.fit(X, y)

@app.route('/')
def home():
    return '''
    <h2>Student Performance Prediction</h2>
    <form method="post" action="/predict">
        Study Hours: <input type="text" name="hours"><br>
        Attendance: <input type="text" name="attendance"><br>
        Previous Marks: <input type="text" name="marks"><br>
        <input type="submit">
    </form>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    h = float(request.form['hours'])
    a = float(request.form['attendance'])
    m = float(request.form['marks'])

    result = model.predict([[h, a, m]])

    return "PASS" if result[0] == 1 else "FAIL"

if __name__ == "__main__":
    app.run(debug=True)