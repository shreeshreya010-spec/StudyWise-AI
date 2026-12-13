
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ---------------------------------
# PAGE SETTINGS
# ---------------------------------

st.set_page_config(
    page_title="StudyWise AI - CBSE",
    page_icon="📚",
    layout="wide"
)

st.title("📚 StudyWise AI 🇮🇳")
st.subheader("CBSE Student Performance Predictor")

st.write(
    "Enter your academic information to receive an estimated "
    "annual examination score."
)

st.info(
    "Educational demonstration only: this version uses fictional "
    "sample data, not real CBSE student records. Predictions are "
    "not official CBSE results or guaranteed marks."
)

# ---------------------------------
# CREATE FICTIONAL SAMPLE DATA
# ---------------------------------

@st.cache_data
def create_sample_data():

    rng = np.random.default_rng(42)
    number_of_students = 1500

    classes = rng.choice(
        ["Class 9", "Class 10", "Class 11", "Class 12"],
        number_of_students
    )

    subjects = rng.choice(
        [
            "Mathematics",
            "Science",
            "English",
            "Social Science",
            "Physics",
            "Chemistry",
            "Biology",
            "Accountancy",
            "Economics",
            "Computer Science"
        ],
        number_of_students
    )

    study_hours = rng.uniform(0.5, 8, number_of_students)
    attendance = rng.uniform(50, 100, number_of_students)

    pt1 = rng.uniform(20, 100, number_of_students)
    pt2 = rng.uniform(20, 100, number_of_students)
    half_yearly = rng.uniform(20, 100, number_of_students)

    # Fictional target values for demonstration
    annual_marks = (
        0.15 * pt1
        + 0.15 * pt2
        + 0.70 * half_yearly
        + 1.2 * (study_hours - 4)
        + 0.08 * (attendance - 75)
        + rng.normal(0, 5, number_of_students)
    )

    annual_marks = np.clip(annual_marks, 0, 100)

    return pd.DataFrame({
        "class": classes,
        "subject": subjects,
        "study_hours": study_hours,
        "attendance": attendance,
        "periodic_test_1": pt1,
        "periodic_test_2": pt2,
        "half_yearly_marks": half_yearly,
        "annual_exam_marks": annual_marks
    })


data = create_sample_data()

# ---------------------------------
# TRAIN MACHINE LEARNING MODEL
# ---------------------------------

features = [
    "class",
    "subject",
    "study_hours",
    "attendance",
    "periodic_test_1",
    "periodic_test_2",
    "half_yearly_marks"
]

X = data[features]
y = data["annual_exam_marks"]

categorical_features = ["class", "subject"]

numeric_features = [
    "study_hours",
    "attendance",
    "periodic_test_1",
    "periodic_test_2",
    "half_yearly_marks"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)

# ---------------------------------
# STUDENT INPUT SECTION
# ---------------------------------

st.header("Enter Your Academic Details")

col1, col2 = st.columns(2)

with col1:

    selected_class = st.selectbox(
        "Select your class",
        ["Class 9", "Class 10", "Class 11", "Class 12"]
    )

    selected_subject = st.selectbox(
        "Select your subject",
        [
            "Mathematics",
            "Science",
            "English",
            "Social Science",
            "Physics",
            "Chemistry",
            "Biology",
            "Accountancy",
            "Economics",
            "Computer Science"
        ]
    )

    study_hours = st.slider(
        "Daily study hours",
        0.0,
        12.0,
        3.0,
        0.5
    )

    attendance = st.slider(
        "Attendance percentage",
        0,
        100,
        85
    )

with col2:

    pt1 = st.number_input(
        "Periodic Test 1 marks (out of 100)",
        min_value=0,
        max_value=100,
        value=60
    )

    pt2 = st.number_input(
        "Periodic Test 2 marks (out of 100)",
        min_value=0,
        max_value=100,
        value=65
    )

    half_yearly = st.number_input(
        "Half-yearly examination marks (out of 100)",
        min_value=0,
        max_value=100,
        value=70
    )

# ---------------------------------
# PREDICTION
# ---------------------------------

if st.button("Predict My Annual Marks", type="primary"):

    student_data = pd.DataFrame([{
        "class": selected_class,
        "subject": selected_subject,
        "study_hours": study_hours,
        "attendance": attendance,
        "periodic_test_1": pt1,
        "periodic_test_2": pt2,
        "half_yearly_marks": half_yearly
    }])

    predicted_marks = model.predict(student_data)[0]

    predicted_marks = np.clip(predicted_marks, 0, 100)

    st.success("Your estimated result is ready!")

    st.metric(
        "Estimated Annual Examination Marks",
        f"{predicted_marks:.1f} / 100"
    )

    if predicted_marks >= 90:
        st.write("Excellent! Keep maintaining your learning habits.")

    elif predicted_marks >= 75:
        st.write("Good progress! Keep practising regularly.")

    elif predicted_marks >= 50:
        st.write("You are making progress. Revise topics and practise more.")

    else:
        st.write("Focus on understanding concepts and seek support when needed.")

    st.caption(
        "This is a model-generated estimate from fictional sample data. "
        "It is not a reliable forecast of an actual student's CBSE result."
    )

# ---------------------------------
# MODEL INFORMATION
# ---------------------------------

st.divider()

st.header("About the Machine Learning Model")

col1, col2 = st.columns(2)

with col1:
    st.metric("Fictional training records", len(data))

with col2:
    st.metric("Mean Absolute Error", f"{mae:.2f} marks")

st.write(
    "Algorithm used: Random Forest Regression."
)

st.write(
    "The model is trained on fictional demonstration records. "
    "Its evaluation score measures performance on a held-out portion "
    "of those same fictional records, not on real CBSE students."
)

# ---------------------------------
# SAMPLE DATA VISUALISATION
# ---------------------------------

st.header("Sample Data Analysis")

fig = None

import matplotlib.pyplot as plt

fig, ax = plt.subplots()

ax.hist(
    data["annual_exam_marks"],
    bins=20
)

ax.set_title("Distribution of Fictional Annual Marks")
ax.set_xlabel("Annual marks")
ax.set_ylabel("Number of sample records")

st.pyplot(fig)

st.subheader("Sample Records")
st.dataframe(data.head(10), use_container_width=True)

st.caption(
    "All records displayed in this demonstration are artificially generated."
)

# ---------------------------------
# ABOUT
# ---------------------------------

st.divider()

st.header("About StudyWise AI")

st.write("""
StudyWise AI is a school-level Artificial Intelligence project
designed around an Indian school and CBSE-oriented context.

It demonstrates how student assessment information can be used
as input to a machine learning model.

The current demonstration uses fictional data. It must not be
used to make real academic decisions or to label students.
""")
