from flask import Flask, render_template, request, send_file
import matplotlib

# Fix matplotlib for macOS
matplotlib.use('Agg')

from datetime import datetime

import matplotlib.pyplot as plt
import joblib
import pandas as pd
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

from reportlab.lib.styles import (
    getSampleStyleSheet
)

app = Flask(__name__)

# Load ML model
model = joblib.load('crime_model.pkl')

state_encoder = joblib.load(
    'state_encoder.pkl'
)

# Crime features
FEATURES = [
    'Rape',
    'K&A',
    'DD',
    'AoW',
    'AoM',
    'DV',
    'WT'
]

# Load dataset
df = pd.read_csv(
    'datasets/crime_data.csv',
    index_col=0
)

# Build location map
location_map = {}

for idx, row in df.iterrows():

    try:

        location_map[int(idx)] = [

            float(row[f])

            for f in FEATURES
        ]

    except:
        pass

# Store latest prediction
latest_data = {}

# Prediction history
prediction_history = []

# Home page
@app.route('/')

def home():

    return render_template(
        'index.html'
    )

# Prediction route
@app.route('/predict',
           methods=['POST'])

def predict():

    global latest_data

    try:

        loc = int(
            request.form['location']
        )

    except:

        return (
            "Invalid location number"
        )

    vals = location_map.get(loc)

    if vals is None:

        return (
            "Location not found"
        )

    # Create dataframe
    X = pd.DataFrame(
        [vals],
        columns=FEATURES
    )

    # Predict state
    pred_num = model.predict(X)[0]

    pred_state = (
        state_encoder
        .inverse_transform([pred_num])[0]
    )

    # Total crimes
    total_crime = sum(vals)

    # Risk level
    if total_crime < 200:

        risk_level = "LOW RISK"

    elif total_crime < 500:

        risk_level = "MEDIUM RISK"

    else:

        risk_level = "HIGH RISK"

    # Top crime
    top_crime = FEATURES[
        vals.index(max(vals))
    ]

    # Store history
    prediction_history.insert(0, {

        'state': pred_state,

        'risk': risk_level,

        'top_crime': top_crime,

        'time': datetime.now()
        .strftime('%d-%m-%Y %H:%M')

    })

    # Keep latest 5
    prediction_history[:] = (
        prediction_history[:5]
    )

    # Generate graph
    plt.figure(figsize=(8,5))

    plt.bar(FEATURES, vals)

    plt.title(
        'Crime Analytics'
    )

    plt.xlabel(
        'Crime Categories'
    )

    plt.ylabel(
        'Cases'
    )

    plt.tight_layout()

    plt.savefig(
        'static/crime_graph.png'
    )

    plt.close()

    # Save latest data
    latest_data = {

        'prediction': pred_state,

        'risk_level': risk_level,

        'top_crime': top_crime,

        'total_crime': total_crime,

        'labels': FEATURES,

        'values': vals
    }

    # Render dashboard
    return render_template(

        'result.html',

        prediction=pred_state,

        risk_level=risk_level,

        top_crime=top_crime,

        total_crime=total_crime,

        labels=FEATURES,

        values=vals,

        history=prediction_history
    )

# Download PDF report
@app.route('/download_report')

def download_report():

    pdf_path = 'crime_report.pdf'

    doc = SimpleDocTemplate(
        pdf_path
    )

    styles = (
        getSampleStyleSheet()
    )

    elements = []

    elements.append(

        Paragraph(
            "AI Crime Intelligence Report",
            styles['Title']
        )
    )

    elements.append(
        Spacer(1,20)
    )

    elements.append(

        Paragraph(
            f"Predicted State: "
            f"{latest_data['prediction']}",
            styles['BodyText']
        )
    )

    elements.append(

        Paragraph(
            f"Risk Level: "
            f"{latest_data['risk_level']}",
            styles['BodyText']
        )
    )

    elements.append(

        Paragraph(
            f"Top Crime: "
            f"{latest_data['top_crime']}",
            styles['BodyText']
        )
    )

    elements.append(

        Paragraph(
            f"Total Crimes: "
            f"{latest_data['total_crime']}",
            styles['BodyText']
        )
    )

    elements.append(
        Spacer(1,20)
    )

    elements.append(

        Image(
            'static/crime_graph.png',
            width=400,
            height=250
        )
    )

    elements.append(
        Spacer(1,20)
    )

    elements.append(

        Paragraph(
            "Generated using Flask, "
            "Machine Learning & "
            "Data Analytics",
            styles['Italic']
        )
    )

    doc.build(elements)

    return send_file(
        pdf_path,
        as_attachment=True
    )

# Run app
if __name__ == '__main__':

    app.run(debug=True)