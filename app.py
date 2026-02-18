"""
Simple Streamlit app for exploratory data analysis on the Iris dataset.

Features:
- load Iris dataset from scikit-learn
- display first rows and summary statistics
- allow selecting numeric columns
- display a histogram and a scatter plot

Run in Codespaces with: `streamlit run app.py`
"""
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris


@st.cache_data
def load_iris_dataframe():
    """Load the Iris dataset and return a pandas DataFrame with target labels."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    # map numeric target to human-readable class names
    target_names = {i: name for i, name in enumerate(iris.target_names)}
    df["target_name"] = df["target"].map(target_names)
    return df


def main():
    st.title("Iris Dataset — Exploratory Data Analysis")

    # Load data
    data = load_iris_dataframe()

    # Show raw data and basic info
    st.header("Dataset Preview")
    st.write("First rows of the dataset:")
    st.dataframe(data.head())

    st.write("Summary statistics for numeric columns:")
    st.write(data.describe())

    # Sidebar controls for column selection and plot settings
    st.sidebar.header("Plot Settings")
    numeric_columns = list(data.select_dtypes(include=["number"]).columns)
    selected_numeric_columns = st.sidebar.multiselect(
        "Select numeric columns for plotting",
        options=numeric_columns,
        default=numeric_columns,
    )

    st.sidebar.markdown("---")
    histogram_column = None
    if selected_numeric_columns:
        histogram_column = st.sidebar.selectbox(
            "Histogram column", options=selected_numeric_columns, index=0
        )
    histogram_bins = st.sidebar.slider("Histogram bins", min_value=5, max_value=50, value=15)

    scatter_x = None
    scatter_y = None
    if selected_numeric_columns:
        scatter_x = st.sidebar.selectbox("Scatter plot: X axis", options=selected_numeric_columns, index=0)
        scatter_y = st.sidebar.selectbox(
            "Scatter plot: Y axis", options=selected_numeric_columns, index=1 if len(selected_numeric_columns) > 1 else 0
        )

    # Histogram
    st.header("Histogram")
    if histogram_column:
        fig_hist, ax_hist = plt.subplots()
        sns.histplot(data[histogram_column], bins=histogram_bins, kde=True, ax=ax_hist)
        ax_hist.set_xlabel(histogram_column)
        ax_hist.set_ylabel("Count")
        st.pyplot(fig_hist)
    else:
        st.info("Select a column for the histogram in the sidebar.")

    # Scatter plot
    st.header("Scatter Plot")
    if scatter_x and scatter_y and scatter_x != scatter_y:
        fig_scatter, ax_scatter = plt.subplots()
        sns.scatterplot(
            x=data[scatter_x],
            y=data[scatter_y],
            hue=data["target_name"],
            palette="deep",
            ax=ax_scatter,
        )
        ax_scatter.set_xlabel(scatter_x)
        ax_scatter.set_ylabel(scatter_y)
        st.pyplot(fig_scatter)
    else:
        st.info("Select two different numeric columns for the scatter plot in the sidebar.")


if __name__ == "__main__":
    main()
