import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Loan Approval Prediction System",
    layout="wide"
)

# =========================================================
# TITLE
# =========================================================
st.title("🏦 Loan Approval Prediction System")

st.markdown("""
### Algorithms Used
- Logistic Regression → Loan Approval / Rejection
- Random Forest → Risk Prediction
- K-Means → Customer Segmentation
- PCA → Feature Reduction
""")

# =========================================================
# LOAD DATASET
# =========================================================
@st.cache_data
def load_data():

    df = pd.read_csv("Loan_default.csv")

    return df

df = load_data()

# =========================================================
# DATA PREVIEW
# =========================================================
st.subheader("📌 Dataset Preview")

st.dataframe(df.head())

# =========================================================
# DATASET INFO
# =========================================================
st.subheader("📊 Dataset Shape")

st.write(df.shape)

st.subheader("📋 Dataset Columns")

st.write(df.columns.tolist())

# =========================================================
# MISSING VALUES
# =========================================================
st.subheader("🔍 Missing Values")

st.write(df.isnull().sum())

# =========================================================
# HANDLE MISSING VALUES
# =========================================================

# Numerical columns
num_cols = df.select_dtypes(include=np.number).columns

for col in num_cols:

    df[col] = df[col].fillna(
        df[col].median()
    )

# Categorical columns
cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:

    df[col] = df[col].fillna(
        df[col].mode()[0]
    )

# =========================================================
# ENCODE CATEGORICAL VARIABLES
# =========================================================
le = LabelEncoder()

for col in cat_cols:

    df[col] = le.fit_transform(
        df[col].astype(str)
    )

# =========================================================
# REMOVE ID COLUMN
# =========================================================
if "LoanID" in df.columns:
    df = df.drop("LoanID", axis=1)

# =========================================================
# TARGET COLUMN
# =========================================================
target_column = "Default"

# =========================================================
# FEATURES AND TARGET
# =========================================================
X = df.drop(target_column, axis=1)

y = df[target_column]

# =========================================================
# FEATURE SCALING
# =========================================================
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# TRAIN TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("⚙️ Model Selection")

model_name = st.sidebar.selectbox(
    "Choose Algorithm",
    [
        "Logistic Regression",
        "Random Forest"
    ]
)

# =========================================================
# LOGISTIC REGRESSION
# =========================================================
if model_name == "Logistic Regression":

    st.subheader("📈 Logistic Regression Results")

    model = LogisticRegression(
        max_iter=1000
    )

# =========================================================
# RANDOM FOREST
# =========================================================
else:

    st.subheader("🌲 Random Forest Results")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

# =========================================================
# TRAIN MODEL
# =========================================================
model.fit(X_train, y_train)

# =========================================================
# PREDICTIONS
# =========================================================
y_pred = model.predict(X_test)

# =========================================================
# EVALUATION
# =========================================================
accuracy = accuracy_score(
    y_test,
    y_pred
)

st.subheader("✅ Model Accuracy")

st.write(f"Accuracy : {accuracy:.4f}")

# =========================================================
# CLASSIFICATION REPORT
# =========================================================
st.subheader("📄 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df)

# =========================================================
# CONFUSION MATRIX
# =========================================================
st.subheader("📌 Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

fig1, ax1 = plt.subplots(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax1
)

ax1.set_xlabel("Predicted")
ax1.set_ylabel("Actual")

st.pyplot(fig1)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================
if model_name == "Random Forest":

    st.subheader("⭐ Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.dataframe(importance_df)

    fig2, ax2 = plt.subplots(figsize=(10, 6))

    sns.barplot(
        x="Importance",
        y="Feature",
        data=importance_df,
        ax=ax2
    )

    st.pyplot(fig2)

# =========================================================
# K-MEANS CLUSTERING
# =========================================================
st.subheader("👥 Customer Segmentation using K-Means")

kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

clusters = kmeans.fit_predict(X_scaled)

# =========================================================
# PCA
# =========================================================
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

cluster_df = pd.DataFrame({
    "PCA1": X_pca[:, 0],
    "PCA2": X_pca[:, 1],
    "Cluster": clusters
})

fig3, ax3 = plt.subplots(figsize=(8, 6))

scatter = ax3.scatter(
    cluster_df["PCA1"],
    cluster_df["PCA2"],
    c=cluster_df["Cluster"]
)

ax3.set_title(
    "Customer Segmentation using PCA + K-Means"
)

ax3.set_xlabel("PCA Component 1")

ax3.set_ylabel("PCA Component 2")

st.pyplot(fig3)

# =========================================================
# EXPLAINED VARIANCE
# =========================================================
st.subheader("📉 PCA Explained Variance Ratio")

variance_df = pd.DataFrame({
    "Component": ["PCA1", "PCA2"],
    "Variance Ratio": pca.explained_variance_ratio_
})

st.dataframe(variance_df)

# =========================================================
# FOOTER
# =========================================================
st.markdown("---")

st.markdown("""
Developed using:
- Streamlit
- Scikit-Learn
- Pandas
- Seaborn
- Matplotlib
""")