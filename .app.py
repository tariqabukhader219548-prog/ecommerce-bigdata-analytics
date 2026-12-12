
import streamlit as st
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import sum, col

st.set_page_config(
    page_title="E-Commerce Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("E-Commerce Big Data Analytics")
st.write("Batch Processing using Apache Spark")

st.sidebar.header("Merchant Portal")
merchant = st.sidebar.text_input("Store Name", "My Store")

uploaded_file = st.file_uploader(
    "Upload Orders CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV file.")

else:
    try:
        pdf = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")
        st.dataframe(pdf.head(10), use_container_width=True)

        st.metric("Total Records", len(pdf))

        if st.button("Run Spark Analysis"):

            spark = (
                SparkSession.builder
                .appName("ECommerceAnalytics")
                .master("local[*]")
                .config("spark.driver.memory", "1g")
                .getOrCreate()
            )

            try:
                df = spark.createDataFrame(pdf)

                st.success("Data loaded into Apache Spark!")

                col1, col2 = st.columns(2)
                col1.metric("Records", df.count())
                col2.metric("Columns", len(df.columns))

                st.subheader("Spark Data Schema")
                st.code(df.schema.simpleString())

                if "quantity" in df.columns and "unit_price" in df.columns:
                    result = (
                        df.withColumn(
                            "sales",
                            col("quantity") * col("unit_price")
                        )
                        .groupBy()
                        .agg(sum("sales").alias("total_revenue"))
                    )

                    revenue = result.first()["total_revenue"]

                    st.metric(
                        "Total Revenue",
                        f"{revenue:,.2f}" if revenue is not None else "0"
                    )

                elif "total_amount" in df.columns:
                    revenue = df.agg(
                        sum("total_amount").alias("revenue")
                    ).first()["revenue"]

                    st.metric(
                        "Total Revenue",
                        f"{revenue:,.2f}" if revenue is not None else "0"
                    )

                else:
                    st.warning(
                        "Revenue could not be calculated. "
                        "Expected quantity and unit_price, "
                        "or total_amount columns."
                    )

                st.subheader("Spark Analysis Preview")
                st.dataframe(
                    df.limit(20).toPandas(),
                    use_container_width=True
                )

            finally:
                spark.stop()

    except Exception as e:
        st.error(f"Processing error: {e}")
