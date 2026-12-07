
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Breast Cancer Tumour Classifier",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main page */
.stApp {
    background-color: #F4F7FB;
    color: #243247;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Force normal text to dark color */
.stApp p,
.stApp label,
.stApp li,
.stApp small {
    color: #334155;
}

/* DARK NAVY HEADER */
.hero {
    background: linear-gradient(135deg, #102A43, #1E4668);
    padding: 35px 38px;
    border-radius: 18px;
    margin-bottom: 25px;
    border-bottom: 5px solid #B58A5A;
}

/* Header title - WHITE */
.hero h1 {
    color: #FFFFFF !important;
    font-size: 36px !important;
    font-weight: 750 !important;
    margin: 0 0 10px 0 !important;
}

/* Header subtitle - WHITE */
.hero p {
    color: #F1F5F9 !important;
    font-size: 16px !important;
    margin: 0 !important;
    line-height: 1.6;
}

/* Section headings */
.section-heading {
    color: #173B5E !important;
    font-size: 23px;
    font-weight: 700;
    margin-top: 28px;
    margin-bottom: 10px;
}

/* Introduction card */
.intro-card {
    background-color: #FFFFFF;
    color: #334155 !important;
    border: 1px solid #D9E3EF;
    border-left: 5px solid #1E5A85;
    border-radius: 12px;
    padding: 20px;
    line-height: 1.7;
    margin-bottom: 20px;
}

/* Medical disclaimer - dark brown with white text */
.disclaimer {
    background-color: #493626;
    color: #FFFFFF !important;
    border-radius: 10px;
    padding: 15px 18px;
    margin: 18px 0;
    font-size: 14px;
    line-height: 1.6;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D9E3EF !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

/* File uploader text */
div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] section {
    color: #334155 !important;
}

/* Upload button */
div[data-testid="stFileUploader"] button {
    background-color: #FFFFFF !important;
    color: #173B5E !important;
    border: 1px solid #1E5A85 !important;
    border-radius: 8px !important;
}

/* Metrics cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D9E3EF !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #173B5E !important;
}

/* Metric labels */
div[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

/* Streamlit info and success messages */
div[data-testid="stAlert"] {
    background-color: #EAF2FF !important;
    border: 1px solid #C7D9F8 !important;
    border-radius: 10px !important;
}

/* Alert text */
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #1E3A5F !important;
}

/* Buttons */
.stButton button {
    background-color: #173B5E !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 10px 22px !important;
}

/* Button hover */
.stButton button:hover {
    background-color: #24577D !important;
    color: #FFFFFF !important;
}

/* Download button */
.stDownloadButton button {
    background-color: #FFFFFF !important;
    color: #173B5E !important;
    border: 1px solid #173B5E !important;
    border-radius: 8px !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B !important;
    font-size: 13px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>Breast Cancer Tumour Classifier</h1>
    <p>
        Machine Learning Based Diagnostic Data Analysis
        <br>
        Support Vector Machine (SVM) Classification
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# INTRODUCTION
# --------------------------------------------------

st.markdown("""
<div class="intro-card">
    <b>Project Overview</b><br><br>
    This application uses a trained Support Vector Machine
    (SVM) model to analyse tumour measurement features
    and classify diagnostic data into Benign or Malignant
    categories.
    <br><br>
    Upload a CSV dataset to explore its records and generate
    predictions using the trained machine learning model.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
    <b>Important Notice:</b>
    This application is developed for educational and
    academic purposes only. It is not a medical diagnosis
    tool and should not be used for clinical decisions.
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL FILES
# --------------------------------------------------

try:
    model = joblib.load("svm_tumour_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")

except Exception:
    st.error(
        "Model files could not be loaded. "
        "Please check that all three model files "
        "are present in the project folder."
    )
    st.stop()

# --------------------------------------------------
# DATASET UPLOAD
# --------------------------------------------------

st.markdown("""
<div class="section-heading">
    Upload Diagnostic Dataset
</div>
""", unsafe_allow_html=True)

st.caption(
    "Upload a CSV file containing the diagnostic "
    "features used during model training."
)

uploaded_file = st.file_uploader(
    "Select CSV file",
    type=["csv"]
)

# --------------------------------------------------
# DATASET PROCESSING
# --------------------------------------------------

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # Dataset overview
        st.markdown("""
        <div class="section-heading">
            Dataset Overview
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Total Records",
                data.shape[0]
            )

        with col2:
            st.metric(
                "Total Columns",
                data.shape[1]
            )

        # Dataset preview
        st.markdown("""
        <div class="section-heading">
            Dataset Preview
        </div>
        """, unsafe_allow_html=True)

        st.caption("Preview of the first 5 records")

        st.dataframe(
            data.head(5),
            use_container_width=True
        )

        # Prepare data
        prediction_data = data.copy()

        # Remove non-feature columns
        columns_to_remove = [
            "id",
            "diagnosis",
            "Unnamed: 32"
        ]

        for column in columns_to_remove:
            if column in prediction_data.columns:
                prediction_data = prediction_data.drop(
                    columns=[column]
                )

        # Check required features
        missing_features = [
            feature for feature in feature_names
            if feature not in prediction_data.columns
        ]

        if missing_features:

            st.error(
                "Some required model features are missing "
                "from the uploaded CSV."
            )

            st.write(missing_features)

        else:

            # Select features in training order
            prediction_data = prediction_data[feature_names]

            # Convert values to numeric
            prediction_data = prediction_data.apply(
                pd.to_numeric,
                errors="coerce"
            )

            # Check missing values
            if prediction_data.isnull().sum().sum() > 0:

                st.error(
                    "Missing or invalid values found "
                    "in the required feature columns."
                )

            else:

                # Scale dataset
                scaled_data = scaler.transform(
                    prediction_data
                )

                # Predict
                predictions = model.predict(
                    scaled_data
                )

                # Convert predictions to labels
                prediction_labels = []

                for prediction in predictions:

                    if prediction == 0:
                        prediction_labels.append("Benign")
                    else:
                        prediction_labels.append("Malignant")

                # Results
                st.markdown("""
                <div class="section-heading">
                    Tumour Classification Results
                </div>
                """, unsafe_allow_html=True)

                results = pd.DataFrame({
                    "Record Number": range(
                        1, len(prediction_labels) + 1
                    ),
                    "Prediction": prediction_labels
                })

                total_predictions = len(prediction_labels)
                benign_count = prediction_labels.count("Benign")
                malignant_count = prediction_labels.count("Malignant")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Total Predictions",
                        total_predictions
                    )

                with col2:
                    st.metric(
                        "Benign",
                        benign_count
                    )

                with col3:
                    st.metric(
                        "Malignant",
                        malignant_count
                    )

                # Display results
                st.dataframe(
                    results,
                    use_container_width=True
                )

                # Download report
                csv_results = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction Report",
                    data=csv_results,
                    file_name="tumour_prediction_results.csv",
                    mime="text/csv"
                )

    except Exception as e:

        st.error(
            "Unable to process the uploaded dataset."
        )

        st.write(str(e))

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Breast Cancer Tumour Classifier
    <br>
    SVM Machine Learning Academic Project
</div>
""", unsafe_allow_html=True)
