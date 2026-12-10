
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="E-Commerce Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 E-Commerce Big Data Analytics")
st.write("Upload your store data and explore business insights.")

st.sidebar.header("Merchant Portal")
merchant = st.sidebar.text_input("Store Name", "My Online Store")

st.header("Upload Store Data")

uploaded_file = st.file_uploader(
    "Upload orders CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        st.success("File uploaded successfully!")
        st.subheader("Data Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.subheader("Dataset Information")

        col1, col2 = st.columns(2)
        col1.metric("Total Records", len(df))
        col2.metric("Total Columns", len(df.columns))

        st.subheader("Available Columns")
        st.write(list(df.columns))

        st.info(
            "Next step: connect this interface "
            "to Apache Spark for batch processing."
        )

    except Exception as e:
        st.error(f"Could not read the file: {e}")

else:
    st.info("Please upload an orders CSV file to begin.")
