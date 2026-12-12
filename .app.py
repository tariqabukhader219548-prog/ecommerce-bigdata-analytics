
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import random

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="E-Commerce Big Data Analytics",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 E-Commerce Big Data Analytics")
st.markdown(
    "### Big Data Processing and Analytics using Apache Spark"
)

# =====================================================
# 2. CUSTOM STYLE
# =====================================================

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. SPARK SESSION
# =====================================================

@st.cache_resource
def create_spark_session():

    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("ECommerceBigDataAnalytics")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


try:
    spark = create_spark_session()

    st.success(
        f"Apache Spark is running successfully | Version: {spark.version}"
    )

except Exception as e:
    st.error(f"Spark initialization error: {str(e)}")
    st.stop()

# =====================================================
# 4. GENERATE SAMPLE DATA
# =====================================================

def generate_sample_data():

    random.seed(42)
    np.random.seed(42)

    number_of_orders = 1000

    products = [
        "Laptop",
        "Smartphone",
        "Tablet",
        "Headphones",
        "Keyboard",
        "Mouse",
        "Monitor",
        "Smart Watch"
    ]

    categories = [
        "Computers",
        "Electronics",
        "Accessories"
    ]

    cities = [
        "Nablus",
        "Jenin",
        "Ramallah",
        "Hebron",
        "Tulkarm"
    ]

    data = []

    for i in range(number_of_orders):

        product = random.choice(products)

        if product == "Laptop":
            category = "Computers"
            price = random.randint(700, 1500)

        elif product in ["Smartphone", "Tablet", "Smart Watch"]:
            category = "Electronics"
            price = random.randint(150, 1000)

        else:
            category = "Accessories"
            price = random.randint(20, 250)

        quantity = random.randint(1, 5)

        data.append({
            "order_id": i + 1,
            "customer_id": random.randint(1000, 1250),
            "product": product,
            "category": category,
            "city": random.choice(cities),
            "quantity": quantity,
            "price": price,
            "order_date": str(
                pd.Timestamp("2026-01-01")
                + pd.Timedelta(days=random.randint(0, 180))
            )[:10]
        })

    return pd.DataFrame(data)


# =====================================================
# 5. SIDEBAR AND DATA UPLOAD
# =====================================================

st.sidebar.title("📂 Data Management")

st.sidebar.write(
    "Upload your e-commerce dataset or use the sample dataset."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        pandas_df = pd.read_csv(uploaded_file)
        st.sidebar.success("File uploaded successfully!")

    except Exception as e:
        st.error(f"CSV reading error: {str(e)}")
        st.stop()

else:

    pandas_df = generate_sample_data()

    st.sidebar.info(
        "Using generated sample dataset (1000 orders)"
    )

# =====================================================
# 6. DATA PREPARATION
# =====================================================

if pandas_df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

# Standardize column names
pandas_df.columns = [
    str(col).strip().lower().replace(" ", "_")
    for col in pandas_df.columns
]

# Avoid duplicate column names
if pandas_df.columns.duplicated().any():
    st.error("The CSV contains duplicate column names.")
    st.stop()

# Convert values into Spark-compatible strings
pandas_df = pandas_df.replace(
    [np.inf, -np.inf], np.nan
)

pandas_df = pandas_df.astype(object).where(
    pd.notna(pandas_df), None
)

# =====================================================
# 7. CONVERT TO SPARK DATAFRAME
# =====================================================

try:

    schema = StructType([
        StructField(str(col), StringType(), True)
        for col in pandas_df.columns
    ])

    records = []

    for row in pandas_df.itertuples(index=False, name=None):

        records.append([
            None if value is None else str(value)
            for value in row
        ])

    df = spark.createDataFrame(
        records,
        schema=schema
    )

except Exception as e:

    st.error(f"Spark data conversion error: {str(e)}")
    st.stop()

# =====================================================
# 8. DATA OVERVIEW
# =====================================================

st.divider()
st.header("1. Data Overview")

total_records = df.count()
total_columns = len(df.columns)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Records",
    f"{total_records:,}"
)

col2.metric(
    "Total Columns",
    total_columns
)

col3.metric(
    "Spark Version",
    spark.version
)

with st.expander("View Original Dataset"):

    st.dataframe(
        pandas_df,
        width="stretch"
    )

with st.expander("View Spark Data Schema"):

    st.code(df._jdf.schema().treeString())

# =====================================================
# 9. DATA CLEANING
# =====================================================

st.divider()
st.header("2. Data Cleaning and Processing")

original_count = df.count()

# Remove duplicate records
df = df.dropDuplicates()

# Remove completely empty records
df = df.na.drop(how="all")

cleaned_count = df.count()

removed_records = original_count - cleaned_count

col1, col2 = st.columns(2)

col1.metric(
    "Original Records",
    f"{original_count:,}"
)

col2.metric(
    "Records Removed",
    f"{removed_records:,}"
)

st.success("Data cleaning completed using Apache Spark.")

# =====================================================
# 10. NUMERIC CONVERSION
# =====================================================

numeric_columns = [
    "quantity",
    "price",
    "revenue"
]

for column in numeric_columns:

    if column in df.columns:

        df = df.withColumn(
            column,
            F.regexp_replace(
                F.col(column),
                ",",
                ""
            ).cast("double")
        )

# Calculate revenue
if "revenue" in df.columns:

    df = df.withColumn(
        "revenue",
        F.col("revenue")
    )

elif "quantity" in df.columns and "price" in df.columns:

    df = df.withColumn(
        "revenue",
        F.col("quantity") * F.col("price")
    )

# =====================================================
# 11. BUSINESS ANALYTICS
# =====================================================

st.divider()
st.header("3. Business Analytics")

if "revenue" in df.columns:

    revenue_stats = df.agg(
        F.sum("revenue").alias("total_revenue"),
        F.avg("revenue").alias("average_revenue"),
        F.max("revenue").alias("maximum_revenue"),
        F.min("revenue").alias("minimum_revenue")
    ).first()

    total_revenue = revenue_stats["total_revenue"] or 0
    average_revenue = revenue_stats["average_revenue"] or 0
    maximum_revenue = revenue_stats["maximum_revenue"] or 0

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Revenue",
        f"{total_revenue:,.2f}"
    )

    c2.metric(
        "Average Revenue",
        f"{average_revenue:,.2f}"
    )

    c3.metric(
        "Maximum Revenue",
        f"{maximum_revenue:,.2f}"
    )

    # Revenue by category
    if "category" in df.columns:

        st.subheader("Revenue by Category")

        category_sales = (
            df.groupBy("category")
            .agg(
                F.sum("revenue").alias("total_revenue")
            )
            .orderBy(F.desc("total_revenue"))
        )

        category_pd = category_sales.toPandas()

        fig = px.bar(
            category_pd,
            x="category",
            y="total_revenue",
            color="category",
            title="Total Revenue by Category",
            text_auto=".2s"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.dataframe(
            category_pd,
            width="stretch"
        )

    # Top products
    if "product" in df.columns:

        st.subheader("Top Selling Products")

        top_products = (
            df.groupBy("product")
            .agg(
                F.sum("revenue").alias("total_revenue")
            )
            .orderBy(F.desc("total_revenue"))
            .limit(10)
        )

        product_pd = top_products.toPandas()

        fig = px.bar(
            product_pd,
            x="product",
            y="total_revenue",
            title="Top Products by Revenue",
            color="product"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

else:

    st.warning(
        "Revenue analysis requires a revenue column "
        "or both quantity and price columns."
    )

# =====================================================
# 12. CUSTOMER ANALYTICS
# =====================================================

st.divider()
st.header("4. Customer Analytics")

if "customer_id" in df.columns:

    unique_customers = (
        df.select("customer_id")
        .distinct()
        .count()
    )

    st.metric(
        "Unique Customers",
        f"{unique_customers:,}"
    )

    customer_orders = (
        df.groupBy("customer_id")
        .agg(
            F.count("*").alias("number_of_orders")
        )
        .orderBy(F.desc("number_of_orders"))
        .limit(10)
    )

    customer_pd = customer_orders.toPandas()

    st.subheader("Top 10 Customers")

    fig = px.bar(
        customer_pd,
        x="customer_id",
        y="number_of_orders",
        title="Customers by Number of Orders"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.dataframe(
        customer_pd,
        width="stretch"
    )

else:

    st.info(
        "Customer analysis requires a customer_id column."
    )

# =====================================================
# 13. GEOGRAPHICAL ANALYTICS
# =====================================================

st.divider()
st.header("5. Geographic Analytics")

if "city" in df.columns:

    city_sales = (
        df.groupBy("city")
        .agg(
            F.count("*").alias("number_of_orders")
        )
        .orderBy(F.desc("number_of_orders"))
    )

    city_pd = city_sales.toPandas()

    fig = px.bar(
        city_pd,
        x="city",
        y="number_of_orders",
        color="city",
        title="Orders by City"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.dataframe(
        city_pd,
        width="stretch"
    )

else:

    st.info(
        "Geographic analysis requires a city column."
    )

# =====================================================
# 14. DATA EXPORT
# =====================================================

st.divider()
st.header("6. Export Processed Data")

try:

    processed_pd = df.limit(10000).toPandas()

    csv_output = processed_pd.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="⬇️ Download Processed Dataset",
        data=csv_output,
        file_name="processed_ecommerce_data.csv",
        mime="text/csv"
    )

except Exception as e:

    st.error(f"Export error: {str(e)}")

# =====================================================
# 15. FOOTER
# =====================================================

st.divider()

st.success(
    "E-Commerce data processing and analytics completed successfully!"
)

st.markdown(
    """
    **Technology Stack**

    - Apache Spark / PySpark
    - Python
    - Streamlit
    - Pandas
    - Plotly

    **Project:** Big Data Analytics in E-Commerce

    **Processing Mode:** Distributed-data framework using Spark
    in local execution mode on Streamlit Cloud.
    """
)



