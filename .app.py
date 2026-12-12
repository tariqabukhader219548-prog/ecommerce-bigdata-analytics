
import streamlit as st
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import sum, count, avg, col

st.set_page_config(
    page_title="E-Commerce Big Data Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 E-Commerce Big Data Analytics")
st.write("Batch data processing using Apache Spark")

st.sidebar.header("Merchant Portal")
merchant = st.sidebar.text_input("Store Name", "My Online Store")

uploaded_file = st.file_uploader(
    "Upload Orders CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        pdf = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")
        st.dataframe(pdf.head(10), use_container_width=True)

        if st.button("Run Spark Analysis"):

            spark = (
                SparkSession.builder
                .appName("ECommerceAnalytics")
                .master("local[*]")
                .config("spark.driver.memory", "1g")
                .getOrCreate()
            )

            df = spark.createDataFrame(pdf)

            st.success("Data loaded into Apache Spark successfully!")

            col1, col2 = st.columns(2)
            col1.metric("Total Records", df.count())
            col2.metric("Total Columns", len(df.columns))

            st.subheader("Spark Data Schema")
            st.code(str(df.schema))

            if "order_id" in df.columns:
                orders = df.select("order_id").distinct().count()
                st.metric("Number of Orders", orders)

            if "total_amount" in df.columns:
                revenue = df.select(
                    sum("total_amount")
                ).first()[0]

                st.metric(
                    "Total Revenue",
                    f"{revenue:,.2f}" if revenue else "0"
                )

            st.subheader("Spark Data Preview")
            st.dataframe(
                df.limit(20).toPandas(),
                use_container_width=True
            )

            spark.stop()

    except Exception as e:
        st.error(f"Processing error: {e}")

else:
    st.info("Upload an orders CSV file to start.")


else:
    st.info("Please upload an orders CSV file to begin.")
