
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# --------------------------------
# 1. WEBSITE SETTINGS
# --------------------------------

st.set_page_config(
    page_title="StudyWise AI",
    page_icon="📚",
    layout="wide"
)


# --------------------------------
# 2. LOAD THE DATASET
# --------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv("student-mat.csv", sep=";")
    return data


data = load_data()


# --------------------------------
# 3. SELECT INPUT AND OUTPUT DATA
# --------------------------------

features = [
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2"
]

X = data[features]
y = data["G3"]


# --------------------------------
# 4. DIVIDE DATA FOR TRAINING
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------
# 5. TRAIN THE AI MODEL
# --------------------------------

@st.cache_resource
def train_model(X_train, y_train):

    model = DecisionTreeRegressor(
        max_depth=4,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


model = train_model(X_train, y_train)


# --------------------------------
# 6. WEBSITE TITLE
# --------------------------------

st.title("📚 StudyWise AI")

st.subheader(
    "Student Academic Performance Predictor"
)

st.write(
    "StudyWise AI analyses academic information "
    "and estimates student performance using "
    "a Machine Learning model."
)

st.divider()


# --------------------------------
# 7. STUDENT INPUT SECTION
# --------------------------------

st.sidebar.title("Student Information")

st.sidebar.write(
    "Enter the student's academic details."
)

studytime = st.sidebar.slider(
    "Weekly Study Time",
    1, 4, 2
)

failures = st.sidebar.slider(
    "Previous Class Failures",
    0, 4, 0
)

absences = st.sidebar.slider(
    "Number of Absences",
    0, 30, 5
)

G1 = st.sidebar.slider(
    "First Period Grade",
    0, 20, 10
)

G2 = st.sidebar.slider(
    "Second Period Grade",
    0, 20, 10
)


# --------------------------------
# 8. PREDICTION SYSTEM
# --------------------------------

st.header("Student Performance Prediction")

if st.button("Predict Performance"):

    input_data = pd.DataFrame(
        [[studytime, failures, absences, G1, G2]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    st.success("Prediction generated!")

    st.metric(
        "Estimated Final Grade",
        f"{prediction:.2f} / 20"
    )

    st.subheader("Study Suggestions")

    if studytime <= 2:
        st.write(
            "• Try developing a regular study routine."
        )

    if absences >= 10:
        st.write(
            "• Review the lessons missed during absences."
        )

    if failures > 0:
        st.write(
            "• Focus on strengthening difficult topics."
        )

    if G1 < 10 or G2 < 10:
        st.write(
            "• Revise topics where previous grades were lower."
        )

    st.caption(
        "This is an educational estimate, not a guaranteed result."
    )


# --------------------------------
# 9. DATASET ANALYSIS
# --------------------------------

st.divider()

st.header("Dataset Analysis")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Students",
    len(data)
)

col2.metric(
    "Average Final Grade",
    round(data["G3"].mean(), 2)
)

col3.metric(
    "Highest Final Grade",
    data["G3"].max()
)


# --------------------------------
# 10. GRADE DISTRIBUTION GRAPH
# --------------------------------

st.subheader("Student Grade Distribution")

fig, ax = plt.subplots()

ax.hist(
    data["G3"],
    bins=10,
    edgecolor="black"
)

ax.set_xlabel("Final Grade")
ax.set_ylabel("Number of Students")
ax.set_title("Distribution of Final Grades")

st.pyplot(fig)

plt.close(fig)


# --------------------------------
# 11. STUDY TIME ANALYSIS
# --------------------------------

st.subheader("Study Time vs Average Final Grade")

study_analysis = data.groupby(
    "studytime"
)["G3"].mean()

st.bar_chart(study_analysis)


# --------------------------------
# 12. MODEL EVALUATION
# --------------------------------

predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

st.divider()

st.header("AI Model Evaluation")

col1, col2 = st.columns(2)

col1.metric(
    "Mean Absolute Error",
    round(mae, 2)
)

col2.metric(
    "R2 Score",
    round(r2, 3)
)

st.write(
    "Mean Absolute Error measures the average "
    "difference between actual and predicted grades."
)

st.write(
    "R2 indicates how well the model explains "
    "variation in the test data."
)


# --------------------------------
# 13. ABOUT THE PROJECT
# --------------------------------

st.divider()

st.header("About StudyWise AI")

st.write("""
StudyWise AI is a Class XII Artificial Intelligence
project developed using Python.

It uses Pandas for data analysis and
Decision Tree Regression for Machine Learning.

The project demonstrates how academic data
can be analysed to understand performance patterns.
""")

st.info(
    "The dataset represents students from Portuguese schools. "
    "It does not represent CBSE students, so predictions "
    "must not be treated as CBSE examination predictions."
)

st.caption(
    "StudyWise AI | Class XII | Artificial Intelligence"
)
