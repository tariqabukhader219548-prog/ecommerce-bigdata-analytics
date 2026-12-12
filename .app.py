
import os
import re
import io
import zipfile
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="E-Commerce | Big Data Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# DARK ENTERPRISE THEME
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080D18;
    color: #E5E7EB;
}

[data-testid="stHeader"] {
    background: rgba(8, 13, 24, 0.95);
}

[data-testid="stSidebar"] {
    background: #0D1423;
    border-right: 1px solid #1F2A40;
}

[data-testid="stSidebar"] * {
    color: #D7DFEE;
}

.block-container {
    padding-top: 1.7rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

p, label, span {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #131F33, #101827);
    border: 1px solid #263650;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
}

[data-testid="stMetricDelta"] {
    color: #38BDF8 !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263650;
    border-radius: 12px;
    overflow: hidden;
}

.stButton > button {
    background: #2563EB;
    color: white;
    border: 0;
    border-radius: 9px;
    padding: 0.55rem 1.1rem;
    font-weight: 600;
}

.stButton > button:hover {
    background: #1D4ED8;
    color: white;
    border: 0;
}

.stDownloadButton > button {
    background: #0F766E;
    color: white;
    border: 0;
    border-radius: 9px;
    font-weight: 600;
}

.stDownloadButton > button:hover {
    background: #115E59;
    color: white;
}

[data-testid="stFileUploader"] {
    background: #101A2B;
    border: 1px dashed #3B82F6;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

div[data-baseweb="select"] > div {
    background: #111C2E;
    border-color: #334155;
}

.stTextInput input, .stNumberInput input {
    background: #111C2E;
    color: white;
    border-color: #334155;
}

hr {
    border-color: #263650;
}

.hero {
    background: linear-gradient(110deg, #142849 0%, #102039 55%, #102D3B 100%);
    border: 1px solid #294365;
    border-radius: 18px;
    padding: 28px 30px;
    margin-bottom: 22px;
}

.hero-title {
    font-size: 29px;
    font-weight: 800;
    color: #F8FAFC;
    margin-bottom: 8px;
}

.hero-subtitle {
    font-size: 14px;
    color: #AFC2DC;
}

.section-label {
    color: #60A5FA;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.info-card {
    background: #111C2E;
    border: 1px solid #263650;
    border-radius: 13px;
    padding: 18px;
    min-height: 110px;
}

.info-card-title {
    color: #94A3B8;
    font-size: 13px;
}

.info-card-value {
    color: #F8FAFC;
    font-size: 25px;
    font-weight: 750;
    margin-top: 8px;
}

.small-muted {
    color: #94A3B8;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SPARK SESSION
# =========================================================

@st.cache_resource(show_spinner="Starting Apache Spark...")
def get_spark():
    spark = (
        SparkSession.builder
        .appName("ECommerceBigDataAnalytics")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


spark = get_spark()


# =========================================================
# SESSION STATE
# =========================================================

if "source_df" not in st.session_state:
    st.session_state.source_df = None

if "processed_df" not in st.session_state:
    st.session_state.processed_df = None

if "source_name" not in st.session_state:
    st.session_state.source_name = "Demo dataset"

if "upload_signature" not in st.session_state:
    st.session_state.upload_signature = None

if "upload_path" not in st.session_state:
    st.session_state.upload_path = None


# =========================================================
# DATA HELPERS
# =========================================================

def clean_column_name(name):
    name = str(name).strip().lower()
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "unnamed_column"


def normalize_columns(df):
    original = df.columns
    cleaned = [clean_column_name(c) for c in original]

    # Ensure column names are unique
    counts = {}
    unique_names = []

    for name in cleaned:
        if name not in counts:
            counts[name] = 0
            unique_names.append(name)
        else:
            counts[name] += 1
            unique_names.append(f"{name}_{counts[name]}")

    return df.toDF(*unique_names)


def find_column(columns, candidates):
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def numeric_column(df, column_name):
    if column_name not in df.columns:
        return df

    return df.withColumn(
        column_name,
        F.regexp_replace(
            F.col(column_name).cast("string"),
            ",",
            ""
        ).cast("double")
    )


def prepare_data(df):
    """Clean and standardize the uploaded data using Spark."""

    df = normalize_columns(df)

    # Remove completely empty rows
    non_empty_condition = None
    for c in df.columns:
        condition = F.col(c).isNotNull() & (
            F.trim(F.col(c).cast("string")) != ""
        )
        non_empty_condition = (
            condition if non_empty_condition is None
            else non_empty_condition | condition
        )

    if non_empty_condition is not None:
        df = df.filter(non_empty_condition)

    # Trim string columns
    for field in df.schema.fields:
        if field.dataType.simpleString() == "string":
            df = df.withColumn(
                field.name,
                F.trim(F.col(field.name))
            )

    # Remove duplicate records
    df = df.dropDuplicates()

    # Common e-commerce column names
    columns = df.columns

    price_col = find_column(
        columns,
        ["price", "item_price", "product_price", "unit_price"]
    )

    quantity_col = find_column(
        columns,
        ["quantity", "qty", "item_quantity"]
    )

    revenue_col = find_column(
        columns,
        ["revenue", "sales", "total_sales", "total_revenue", "amount"]
    )

    # Convert numeric fields
    for c in ["price", "item_price", "product_price", "unit_price",
              "quantity", "qty", "item_quantity", "revenue",
              "sales", "total_sales", "total_revenue", "amount",
              "freight_value", "payment_value", "review_score"]:
        if c in df.columns:
            df = numeric_column(df, c)

    columns = df.columns

    price_col = find_column(
        columns,
        ["price", "item_price", "product_price", "unit_price"]
    )

    quantity_col = find_column(
        columns,
        ["quantity", "qty", "item_quantity"]
    )

    revenue_col = find_column(
        columns,
        ["revenue", "sales", "total_sales", "total_revenue", "amount"]
    )

    # Standard quantity column
    if quantity_col:
        df = df.withColumn(
            "analysis_quantity",
            F.coalesce(F.col(quantity_col).cast("double"), F.lit(1.0))
        )
    elif "order_item_id" in df.columns:
        # In item-level Olist data, each row represents an order item.
        df = df.withColumn("analysis_quantity", F.lit(1.0))
    else:
        df = df.withColumn("analysis_quantity", F.lit(1.0))

    # Standard revenue column
    if revenue_col:
        df = df.withColumn(
            "analysis_revenue",
            F.coalesce(F.col(revenue_col).cast("double"), F.lit(0.0))
        )
    elif price_col:
        df = df.withColumn(
            "analysis_revenue",
            F.coalesce(F.col(price_col).cast("double"), F.lit(0.0))
            * F.col("analysis_quantity")
        )
    else:
        df = df.withColumn("analysis_revenue", F.lit(0.0))

    # Standard price column
    if price_col:
        df = df.withColumn(
            "analysis_price",
            F.coalesce(F.col(price_col).cast("double"), F.lit(0.0))
        )
    else:
        df = df.withColumn(
            "analysis_price",
            F.when(
                F.col("analysis_quantity") > 0,
                F.col("analysis_revenue") / F.col("analysis_quantity")
            ).otherwise(0.0)
        )

    return df


def make_demo_data():
    """Create a small demo dataset when no CSV is uploaded."""

    rows = [
        ("O1001", "C001", "Laptop", "Electronics", "Nablus", 1, 850.0, "2026-01-05"),
        ("O1002", "C002", "Phone", "Electronics", "Jenin", 2, 420.0, "2026-01-08"),
        ("O1003", "C003", "Desk", "Furniture", "Nablus", 1, 180.0, "2026-02-12"),
        ("O1004", "C001", "Headphones", "Electronics", "Nablus", 2, 45.0, "2026-02-18"),
        ("O1005", "C004", "Chair", "Furniture", "Tulkarm", 3, 75.0, "2026-03-02"),
        ("O1006", "C005", "Shoes", "Fashion", "Jenin", 1, 60.0, "2026-03-11"),
        ("O1007", "C006", "Watch", "Fashion", "Nablus", 2, 110.0, "2026-04-07"),
        ("O1008", "C002", "Tablet", "Electronics", "Jenin", 1, 300.0, "2026-04-19"),
        ("O1009", "C007", "Sofa", "Furniture", "Qalqilya", 1, 520.0, "2026-05-09"),
        ("O1010", "C008", "Bag", "Fashion", "Tulkarm", 2, 35.0, "2026-05-20"),
    ]

    columns = [
        "order_id", "customer_id", "product_name", "category",
        "customer_city", "quantity", "price", "order_date"
    ]

    pdf = pd.DataFrame(rows, columns=columns)
    return spark.createDataFrame(pdf)


def money(value):
    try:
        return f"${float(value):,.2f}"
    except Exception:
        return "$0.00"


def safe_count(df):
    return df.count()


def get_first_existing(columns, candidates):
    return find_column(columns, candidates)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:8px 2px 22px 2px;">
        <div style="font-size:12px;color:#60A5FA;font-weight:700;letter-spacing:2px;">
            BIG DATA PLATFORM
        </div>
        <div style="font-size:22px;font-weight:800;color:#F8FAFC;margin-top:5px;">
            E-Commerce
        </div>
        <div style="font-size:12px;color:#94A3B8;margin-top:4px;">
            Analytics & Processing
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Data Upload",
            "Data Explorer",
            "Sales Analytics",
            "Product Analytics",
            "Customer & Location",
            "Export Center"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**SYSTEM STATUS**")
    st.success("Apache Spark connected")

    if st.session_state.source_df is not None:
        st.info("Dataset loaded")
    else:
        st.warning("Demo data active")

    st.markdown("""
    <div style="font-size:11px;color:#64748B;margin-top:25px;">
        E-Commerce Big Data Analytics<br>
        Batch Processing • Apache Spark
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# LOAD DEMO DATA IF NEEDED
# =========================================================

if st.session_state.source_df is None:
    try:
        demo_df = make_demo_data()
        st.session_state.source_df = demo_df
        st.session_state.processed_df = prepare_data(demo_df)
        st.session_state.source_name = "Demo dataset"
    except Exception as e:
        st.error(f"Could not initialize demo data: {e}")
        st.stop()


# =========================================================
# COMMON DATA REFERENCES
# =========================================================

source_df = st.session_state.source_df
processed_df = st.session_state.processed_df

if processed_df is None:
    processed_df = prepare_data(source_df)
    st.session_state.processed_df = processed_df

total_rows = processed_df.count()
total_columns = len(processed_df.columns)

total_revenue = (
    processed_df
    .agg(F.sum("analysis_revenue").alias("total"))
    .first()["total"] or 0
)

total_quantity = (
    processed_df
    .agg(F.sum("analysis_quantity").alias("total"))
    .first()["total"] or 0
)

customer_col = get_first_existing(
    processed_df.columns,
    ["customer_id", "customer_unique_id", "user_id", "client_id"]
)

order_col = get_first_existing(
    processed_df.columns,
    ["order_id", "order_number", "transaction_id"]
)

product_col = get_first_existing(
    processed_df.columns,
    ["product_name", "product_id", "product", "item_name"]
)

category_col = get_first_existing(
    processed_df.columns,
    ["product_category_name_english", "category", "product_category_name",
     "category_name"]
)

city_col = get_first_existing(
    processed_df.columns,
    ["random_geo_city", "customer_city", "city", "shipping_city"]
)

date_col = get_first_existing(
    processed_df.columns,
    ["order_date", "order_purchase_timestamp", "purchase_date",
     "created_at", "date"]
)


# =========================================================
# REUSABLE PAGE HEADER
# =========================================================

def page_header(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <div class="section-label">E-COMMERCE DATA INTELLIGENCE</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def chart_layout(fig, height=370):
    fig.update_layout(
        height=height,
        paper_bgcolor="#111C2E",
        plot_bgcolor="#111C2E",
        font=dict(color="#CBD5E1", family="Inter"),
        margin=dict(l=25, r=20, t=45, b=35),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1")
        ),
        xaxis=dict(
            gridcolor="#263650",
            linecolor="#334155",
            zerolinecolor="#263650"
        ),
        yaxis=dict(
            gridcolor="#263650",
            linecolor="#334155",
            zerolinecolor="#263650"
        )
    )
    return fig


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    page_header(
        "Executive Dashboard",
        "A unified overview of your e-commerce business performance."
    )

    st.caption(
        f"Active dataset: {st.session_state.source_name} "
        f" | Processing engine: Apache Spark"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_rows:,}")
    c2.metric("Total Revenue", money(total_revenue))
    c3.metric("Total Quantity", f"{total_quantity:,.0f}")

    if customer_col:
        customers = processed_df.select(customer_col).distinct().count()
    else:
        customers = 0

    c4.metric("Unique Customers", f"{customers:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Revenue by Category")

        if category_col:
            category_data = (
                processed_df
                .groupBy(category_col)
                .agg(F.sum("analysis_revenue").alias("revenue"))
                .orderBy(F.desc("revenue"))
                .limit(10)
                .toPandas()
            )

            if not category_data.empty:
                fig = px.bar(
                    category_data,
                    x="revenue",
                    y=category_col,
                    orientation="h",
                    color="revenue",
                    color_continuous_scale="Blues",
                    title="Top Categories by Revenue"
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(chart_layout(fig), width="stretch")
            else:
                st.info("No category data available.")
        else:
            st.info("No category column was detected.")

    with right:
        st.subheader("Top Products")

        if product_col:
            product_data = (
                processed_df
                .groupBy(product_col)
                .agg(F.sum("analysis_revenue").alias("revenue"))
                .orderBy(F.desc("revenue"))
                .limit(10)
                .toPandas()
            )

            if not product_data.empty:
                fig = px.bar(
                    product_data,
                    x="revenue",
                    y=product_col,
                    orientation="h",
                    color="revenue",
                    color_continuous_scale="Teal",
                    title="Top Products by Revenue"
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(chart_layout(fig), width="stretch")
            else:
                st.info("No product data available.")
        else:
            st.info("No product column was detected.")

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(
        processed_df.limit(10).toPandas(),
        width="stretch",
        hide_index=True
    )


# =========================================================
# DATA UPLOAD
# =========================================================

elif page == "Data Upload":

    page_header(
        "Data Upload Center",
        "Upload your e-commerce CSV dataset and prepare it for Spark processing."
    )

    st.markdown("### Upload CSV file")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Maximum configured upload size: 250 MB."
    )

    st.caption(
        "Supported format: CSV. For large datasets, use a stable internet connection."
    )

    if uploaded_file is not None:

        file_signature = (
            uploaded_file.name,
            uploaded_file.size
        )

        if st.session_state.upload_signature != file_signature:

            if uploaded_file.size > 250 * 1024 * 1024:
                st.error("The file exceeds the configured 250 MB limit.")
            else:
                try:
                    with st.spinner("Saving uploaded file and loading it into Spark..."):

                        suffix = Path(uploaded_file.name).suffix or ".csv"

                        temp_file = tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=suffix
                        )

                        temp_file.write(uploaded_file.getbuffer())
                        temp_file.flush()
                        temp_file.close()

                        new_df = (
                            spark.read
                            .option("header", "true")
                            .option("inferSchema", "true")
                            .option("mode", "PERMISSIVE")
                            .option("encoding", "UTF-8")
                            .csv(temp_file.name)
                        )

                        new_df = normalize_columns(new_df)

                        # Validate that the file contains columns and records
                        if len(new_df.columns) == 0:
                            raise ValueError("The CSV file has no readable columns.")

                        new_df.limit(1).count()

                        cleaned_df = prepare_data(new_df)

                        st.session_state.source_df = new_df
                        st.session_state.processed_df = cleaned_df
                        st.session_state.source_name = uploaded_file.name
                        st.session_state.upload_signature = file_signature
                        st.session_state.upload_path = temp_file.name

                    st.success("Dataset uploaded and loaded into Apache Spark.")

                except Exception as e:
                    st.error(f"Upload or processing error: {str(e)}")
                    st.info(
                        "If the upload was interrupted, try again with a stable "
                        "connection or a smaller CSV file."
                    )

    st.divider()

    st.subheader("Current Dataset")

    st.write(f"**File:** {st.session_state.source_name}")
    st.write(f"**Rows:** {total_rows:,}")
    st.write(f"**Columns:** {total_columns:,}")

    if st.button("Restore Demo Dataset"):
        demo_df = make_demo_data()
        st.session_state.source_df = demo_df
        st.session_state.processed_df = prepare_data(demo_df)
        st.session_state.source_name = "Demo dataset"
        st.session_state.upload_signature = None
        st.session_state.upload_path = None
        st.rerun()


# =========================================================
# DATA EXPLORER
# =========================================================

elif page == "Data Explorer":

    page_header(
        "Data Explorer",
        "Inspect the structure, quality, and contents of your dataset."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{total_rows:,}")
    c2.metric("Columns", f"{total_columns:,}")
    c3.metric("Duplicate Rows", "Removed during cleaning")

    st.subheader("Column Information")

    schema_rows = []
    for field in processed_df.schema.fields:
        schema_rows.append({
            "Column": field.name,
            "Data Type": field.dataType.simpleString(),
            "Nullable": field.nullable
        })

    st.dataframe(
        pd.DataFrame(schema_rows),
        width="stretch",
        hide_index=True
    )

    st.subheader("Filter and Preview")

    selected_column = st.selectbox(
        "Select a column to filter",
        ["None"] + processed_df.columns
    )

    filtered_df = processed_df

    if selected_column != "None":
        filter_value = st.text_input(
            f"Search in {selected_column}",
            placeholder="Enter a value..."
        )

        if filter_value:
            filtered_df = processed_df.filter(
                F.col(selected_column).cast("string").contains(filter_value)
            )

    st.dataframe(
        filtered_df.limit(500).toPandas(),
        width="stretch",
        hide_index=True
    )

    st.caption("Preview is limited to 500 rows to keep the interface responsive.")


# =========================================================
# SALES ANALYTICS
# =========================================================

elif page == "Sales Analytics":

    page_header(
        "Sales Analytics",
        "Understand revenue, sales volume, and purchasing trends."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Revenue", money(total_revenue))
    c2.metric("Items / Quantity", f"{total_quantity:,.0f}")

    if order_col:
        order_count = processed_df.select(order_col).distinct().count()
    else:
        order_count = total_rows

    c3.metric("Orders / Records", f"{order_count:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Revenue Distribution")

        if category_col:
            sales_by_category = (
                processed_df
                .groupBy(category_col)
                .agg(F.sum("analysis_revenue").alias("revenue"))
                .orderBy(F.desc("revenue"))
                .limit(12)
                .toPandas()
            )

            if not sales_by_category.empty:
                fig = px.pie(
                    sales_by_category,
                    names=category_col,
                    values="revenue",
                    hole=0.55,
                    title="Revenue Share by Category"
                )
                st.plotly_chart(chart_layout(fig), width="stretch")
            else:
                st.info("No sales data available.")
        else:
            st.info("Category column not found.")

    with right:
        st.subheader("Revenue Trend")

        if date_col:
            monthly = (
                processed_df
                .withColumn(
                    "analysis_month",
                    F.date_format(
                        F.to_timestamp(F.col(date_col)),
                        "yyyy-MM"
                    )
                )
                .filter(F.col("analysis_month").isNotNull())
                .groupBy("analysis_month")
                .agg(F.sum("analysis_revenue").alias("revenue"))
                .orderBy("analysis_month")
                .toPandas()
            )

            if not monthly.empty:
                fig = px.line(
                    monthly,
                    x="analysis_month",
                    y="revenue",
                    markers=True,
                    title="Monthly Revenue"
                )
                st.plotly_chart(chart_layout(fig), width="stretch")
            else:
                st.info(
                    "A date column was detected, but its values could not be "
                    "parsed into dates."
                )
        else:
            st.info("No date column was detected.")

    st.subheader("Sales Summary by Category")

    if category_col:
        summary = (
            processed_df
            .groupBy(category_col)
            .agg(
                F.sum("analysis_revenue").alias("Revenue"),
                F.sum("analysis_quantity").alias("Quantity"),
                F.count("*").alias("Records")
            )
            .orderBy(F.desc("Revenue"))
        )

        st.dataframe(
            summary.limit(100).toPandas(),
            width="stretch",
            hide_index=True
        )


# =========================================================
# PRODUCT ANALYTICS
# =========================================================

elif page == "Product Analytics":

    page_header(
        "Product Analytics",
        "Identify top-performing products and categories."
    )

    if product_col:
        product_summary = (
            processed_df
            .groupBy(product_col)
            .agg(
                F.sum("analysis_revenue").alias("Revenue"),
                F.sum("analysis_quantity").alias("Quantity"),
                F.count("*").alias("Records")
            )
            .orderBy(F.desc("Revenue"))
        )

        st.subheader("Top 20 Products by Revenue")

        top_products = product_summary.limit(20).toPandas()

        if not top_products.empty:
            fig = px.bar(
                top_products,
                x="Revenue",
                y=product_col,
                orientation="h",
                color="Revenue",
                color_continuous_scale="Blues"
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(chart_layout(fig, 500), width="stretch")

        st.subheader("Product Performance Table")
        st.dataframe(
            product_summary.limit(100).toPandas(),
            width="stretch",
            hide_index=True
        )
    else:
        st.warning("No product name or product ID column was found.")

    if category_col:
        st.subheader("Category Performance")

        category_summary = (
            processed_df
            .groupBy(category_col)
            .agg(
                F.sum("analysis_revenue").alias("Revenue"),
                F.sum("analysis_quantity").alias("Quantity")
            )
            .orderBy(F.desc("Revenue"))
        )

        st.dataframe(
            category_summary.limit(100).toPandas(),
            width="stretch",
            hide_index=True
        )


# =========================================================
# CUSTOMER & LOCATION ANALYTICS
# =========================================================

elif page == "Customer & Location":

    page_header(
        "Customer & Location Analytics",
        "Explore customer activity and geographic distribution."
    )

    if customer_col:
        customer_count = (
            processed_df
            .select(customer_col)
            .distinct()
            .count()
        )

        st.metric("Unique Customers", f"{customer_count:,}")

        customer_summary = (
            processed_df
            .groupBy(customer_col)
            .agg(
                F.sum("analysis_revenue").alias("Total_Spending"),
                F.count("*").alias("Records")
            )
            .orderBy(F.desc("Total_Spending"))
        )

        st.subheader("Top Customers by Spending")
        st.dataframe(
            customer_summary.limit(20).toPandas(),
            width="stretch",
            hide_index=True
        )
    else:
        st.info("No customer ID column was detected.")

    st.divider()

    if city_col:
        st.subheader("Geographic Distribution")

        city_summary = (
            processed_df
            .groupBy(city_col)
            .agg(
                F.count("*").alias("Records"),
                F.sum("analysis_revenue").alias("Revenue")
            )
            .orderBy(F.desc("Records"))
            .limit(20)
            .toPandas()
        )

        if not city_summary.empty:
            fig = px.bar(
                city_summary,
                x="Records",
                y=city_col,
                orientation="h",
                color="Revenue",
                color_continuous_scale="Teal",
                title="Top Cities by Number of Records"
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(chart_layout(fig, 500), width="stretch")

            st.dataframe(
                city_summary,
                width="stretch",
                hide_index=True
            )
    else:
        st.info("No city or geographic column was detected.")


# =========================================================
# EXPORT CENTER
# =========================================================

elif page == "Export Center":

    page_header(
        "Export Center",
        "Download your cleaned dataset and analytical results."
    )

    st.metric("Processed Records", f"{total_rows:,}")

    st.subheader("Export Processed Dataset")

    st.write(
        "The exported dataset includes the standardized analysis columns "
        "`analysis_revenue`, `analysis_quantity`, and `analysis_price`."
    )

    if st.button("Prepare Processed CSV", type="primary"):

        try:
            with st.spinner("Preparing CSV export using Spark..."):

                export_dir = tempfile.mkdtemp(prefix="spark_export_")

                (
                    processed_df
                    .coalesce(1)
                    .write
                    .mode("overwrite")
                    .option("header", "true")
                    .option("encoding", "UTF-8")
                    .csv(export_dir)
                )

                part_files = [
                    os.path.join(export_dir, f)
                    for f in os.listdir(export_dir)
                    if f.startswith("part-") and f.endswith(".csv")
                ]

                if not part_files:
                    raise RuntimeError("Spark did not create an output CSV file.")

                zip_path = os.path.join(export_dir, "processed_dataset.zip")

                with zipfile.ZipFile(
                    zip_path,
                    "w",
                    compression=zipfile.ZIP_DEFLATED
                ) as zip_file:
                    zip_file.write(
                        part_files[0],
                        arcname="processed_dataset.csv"
                    )

                st.session_state.export_path = zip_path

            st.success("Export file is ready.")

        except Exception as e:
            st.error(f"Export failed: {str(e)}")

    if st.session_state.get("export_path"):
        export_path = st.session_state.export_path

        if os.path.exists(export_path):
            with open(export_path, "rb") as export_file:
                export_bytes = export_file.read()

            st.download_button(
                label="Download Processed Dataset (ZIP)",
                data=export_bytes,
                file_name="processed_ecommerce_dataset.zip",
                mime="application/zip",
                width="stretch"
            )

    st.divider()

    st.subheader("Export Sales Summary")

    if category_col:
        summary = (
            processed_df
            .groupBy(category_col)
            .agg(
                F.sum("analysis_revenue").alias("revenue"),
                F.sum("analysis_quantity").alias("quantity"),
                F.count("*").alias("records")
            )
            .orderBy(F.desc("revenue"))
            .toPandas()
        )

        summary_csv = summary.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            "Download Sales Summary CSV",
            data=summary_csv,
            file_name="sales_summary.csv",
            mime="text/csv",
            width="stretch"
        )
    else:
        st.info("A category column is required for this summary.")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="text-align:center;padding:12px;color:#64748B;font-size:12px;">
    E-Commerce Big Data Analytics Platform
    <br>
    Powered by Apache Spark • Streamlit • Plotly
    <br>
    Batch Data Processing & Business Intelligence
</div>
""", unsafe_allow_html=True)
