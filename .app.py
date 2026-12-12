
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="E-Commerce Big Data Analytics",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 E-Commerce Big Data Analytics")
st.caption("Big Data Analytics using Apache Spark")

# -----------------------------
# Spark session
# -----------------------------
@st.cache_resource
def create_spark():
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("ECommerceBigDataAnalytics")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )

try:
    spark = create_spark()
    st.success(f"Apache Spark is running | Version: {spark.version}")
except Exception as e:
    st.error(f"Spark initialization failed: {e}")
    st.stop()

# -----------------------------
# Sample dataset
# -----------------------------
def create_sample_data():
    return pd.DataFrame({
        "order_id": range(1, 101),
        "customer_id": np.random.randint(1000, 1050, 100),
        "product": np.random.choice(
            ["Laptop", "Phone", "Tablet", "Headphones", "Keyboard"],
            100
        ),
        "category": np.random.choice(
            ["Electronics", "Accessories", "Computers"],
            100
        ),
        "city": np.random.choice(
            ["Nablus", "Jenin", "Ramallah", "Hebron"],
            100
        ),
        "quantity": np.random.randint(1, 5, 100),
        "price": np.random.randint(20, 1500, 100),
        "order_date": pd.date_range(
            "2026-01-01", periods=100
        ).astype(str)
    })

# -----------------------------
# Upload data
# -----------------------------
st.sidebar.header("Data Management")

uploaded_file = st.sidebar.file_uploader(
    "Upload an e-commerce CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        pandas_df = pd.read_csv(uploaded_file)
        st.sidebar.success("File uploaded successfully")
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()
else:
    st.sidebar.info("Using sample e-commerce data")
    pandas_df = create_sample_data()

# Normalize column names
pandas_df.columns = [
    str(c).strip().lower().replace(" ", "_")
    for c in pandas_df.columns
]

if pandas_df.empty:
    st.warning("The dataset is empty.")
    st.stop()

if len(pandas_df.columns) == 0:
    st.error("The CSV file has no columns.")
    st.stop()

# -----------------------------
# Convert to Spark DataFrame
# -----------------------------
try:
    pandas_df = pandas_df.replace({np.nan: None})
    df = spark.createDataFrame(pandas_df)
except Exception as e:
    st.error(f"Spark could not process this dataset: {e}")
    st.stop()

# -----------------------------
# Data overview
# -----------------------------
st.header("1. Data Overview")

col1, col2, col3 = st.columns(3)

total_rows = df.count()
total_columns = len(df.columns)

col1.metric("Total Records", f"{total_rows:,}")
col2.metric("Total Columns", total_columns)
col3.metric("Spark Version", spark.version)

with st.expander("View uploaded dataset"):
    st.dataframe(pandas_df, use_container_width=True)

with st.expander("Data schema"):
    df.printSchema()
    st.code(df.schema.simpleString())

# -----------------------------
# Data cleaning
# -----------------------------
st.header("2. Data Processing")

original_count = df.count()

df = df.dropDuplicates()
df = df.na.drop(how="all")

cleaned_count = df.count()

st.metric(
    "Duplicate / Empty Rows Removed",
    original_count - cleaned_count
)

# Convert numeric columns when possible
for column in ["quantity", "price", "revenue"]:
    if column in df.columns:
        df = df.withColumn(
            column,
            F.col(column).cast("double")
        )

# Calculate revenue
if "revenue" not in df.columns:
    if "quantity" in df.columns and "price" in df.columns:
        df = df.withColumn(
            "revenue",
            F.col("quantity") * F.col("price")
        )

# -----------------------------
# Analytics
# -----------------------------
st.header("3. Business Analytics")

if "revenue" in df.columns:
    stats = df.agg(
        F.sum("revenue").alias("total_revenue"),
        F.avg("revenue").alias("average_revenue"),
        F.max("revenue").alias("maximum_revenue")
    ).first()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Revenue",
        f"{stats['total_revenue'] or 0:,.2f}"
    )

    c2.metric(
        "Average Revenue",
        f"{stats['average_revenue'] or 0:,.2f}"
    )

    c3.metric(
        "Maximum Revenue",
        f"{stats['maximum_revenue'] or 0:,.2f}"
    )

    if "category" in df.columns:
        st.subheader("Revenue by Category")

        category_sales = (
            df.groupBy("category")
            .agg(F.sum("revenue").alias("total_revenue"))
            .orderBy(F.desc("total_revenue"))
        )

        category_pd = category_sales.toPandas()

        st.bar_chart(
            category_pd.set_index("category")["total_revenue"]
        )

        st.dataframe(category_pd, use_container_width=True)

    if "product" in df.columns:
        st.subheader("Top Products")

        top_products = (
            df.groupBy("product")
            .agg(F.sum("revenue").alias("total_revenue"))
            .orderBy(F.desc("total_revenue"))
            .limit(10)
        )

        st.dataframe(
            top_products.toPandas(),
            use_container_width=True
        )

else:
    st.info(
        "Revenue analysis requires either a revenue column "
        "or both quantity and price columns."
    )

# -----------------------------
# Customer analytics
# -----------------------------
st.header("4. Customer Analytics")

if "customer_id" in df.columns:
    customer_count = (
        df.select("customer_id")
        .distinct()
        .count()
    )

    st.metric("Unique Customers", f"{customer_count:,}")

    customer_orders = (
        df.groupBy("customer_id")
        .count()
        .orderBy(F.desc("count"))
        .limit(10)
    )

    st.subheader("Top Customers by Number of Orders")
    st.dataframe(
        customer_orders.toPandas(),
        use_container_width=True
    )

# -----------------------------
# Geographic analytics
# -----------------------------
if "city" in df.columns:
    st.header("5. Geographic Analytics")

    city_sales = (
        df.groupBy("city")
        .agg(F.count("*").alias("orders"))
        .orderBy(F.desc("orders"))
    )

    st.bar_chart(
        city_sales.toPandas().set_index("city")["orders"]
    )

# -----------------------------
# Export results
# -----------------------------
st.header("6. Export Processed Data")

result_pd = df.limit(10000).toPandas()

csv_data = result_pd.to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="Download Processed CSV",
    data=csv_data,
    file_name="processed_ecommerce_data.csv",
    mime="text/csv"
)

st.success("Data processing and analytics completed successfully.")

st.caption(
    "Powered by Apache Spark | E-Commerce Big Data Analytics Project"
)

