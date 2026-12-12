
import streamlit as st
import pandas as pd
import numpy as np
import os
import tempfile

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# =====================================
# 1. Application Configuration
# =====================================

st.set_page_config(
    page_title="E-Commerce Big Data Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 E-Commerce Big Data Analytics")

st.write(
    "A multi-format data analytics platform "
    "powered by Apache Spark."
)

st.sidebar.title("Merchant Portal")

merchant = st.sidebar.text_input(
    "Store Name",
    "My Online Store"
)

st.sidebar.info(
    "Upload your structured business data "
    "to analyze your store performance."
)


# =====================================
# 2. Supported File Formats
# =====================================

SUPPORTED_FORMATS = [
    "csv",
    "tsv",
    "xlsx",
    "xls",
    "xlsm",
    "json",
    "xml",
    "parquet"
]


# =====================================
# 3. Read Uploaded Files
# =====================================

def read_structured_file(file):

    filename = file.name.lower()

    if filename.endswith(".csv"):
        return pd.read_csv(file)

    elif filename.endswith(".tsv"):
        return pd.read_csv(file, sep="\t")

    elif filename.endswith((".xlsx", ".xls", ".xlsm")):
        return pd.read_excel(file)

    elif filename.endswith(".json"):
        return pd.json_normalize(
            pd.read_json(file).to_dict(orient="records")
        )

    elif filename.endswith(".xml"):
        return pd.read_xml(file)

    elif filename.endswith(".parquet"):
        return pd.read_parquet(file)

    else:
        raise ValueError(
            "This file format is not supported."
        )


# =====================================
# 4. Prepare Data for Spark
# =====================================

def prepare_for_spark(pdf):

    pdf = pdf.copy()

    # Remove completely empty columns
    pdf = pdf.dropna(axis=1, how="all")

    if pdf.empty or len(pdf.columns) == 0:
        raise ValueError("The uploaded file contains no usable data.")

    for column in pdf.columns:

        if pd.api.types.is_numeric_dtype(pdf[column]):
            pdf[column] = pd.to_numeric(
                pdf[column],
                errors="coerce"
            ).astype(float)

        else:
            values = pdf[column].astype("string")

            pdf[column] = (
                values.astype(object)
                .where(values.notna(), None)
            )

    return pdf


# =====================================
# 5. Find Columns Automatically
# =====================================

def find_column(columns, candidates):

    lookup = {
        str(column).strip().lower(): column
        for column in columns
    }

    for candidate in candidates:

        if candidate in lookup:
            return lookup[candidate]

    return None


# =====================================
# 6. Upload Files
# =====================================

st.header("1. Upload Store Data")

uploaded_files = st.file_uploader(
    "Select one or more structured data files",
    type=SUPPORTED_FORMATS,
    accept_multiple_files=True
)

st.caption(
    "Supported: CSV, TSV, XLSX, XLS, XLSM, JSON, XML and Parquet."
)


# =====================================
# 7. Preview Uploaded Data
# =====================================

if uploaded_files:

    st.subheader("Uploaded Files")

    for file in uploaded_files:

        st.write(f"📁 {file.name}")

        try:

            preview = read_structured_file(file)

            st.write("Data Preview")

            st.dataframe(
                preview.head(10),
                use_container_width=True
            )

            st.write("Columns:")
            st.write(list(preview.columns))

            st.caption(
                f"Rows: {len(preview)} | "
                f"Columns: {len(preview.columns)}"
            )

        except Exception as error:

            st.error(
                f"Could not read {file.name}: {error}"
            )

    # =================================
    # 8. Run Apache Spark
    # =================================

    st.divider()

    st.header("2. Apache Spark Processing")

    if st.button(
        "🚀 Run Spark Analysis",
        type="primary",
        use_container_width=True
    ):

        spark = None

        try:

            with st.spinner(
                "Starting Apache Spark and processing data..."
            ):

                spark = (
                    SparkSession.builder
                    .appName("ECommerceAnalytics")
                    .master("local[*]")
                    .config("spark.driver.memory", "1g")
                    .config(
                        "spark.sql.execution.arrow.pyspark.enabled",
                        "false"
                    )
                    .getOrCreate()
                )

                spark.sparkContext.setLogLevel("ERROR")

                st.success(
                    "Apache Spark started successfully!"
                )

                st.subheader("Processing Results")

                # Process each uploaded file
                for file in uploaded_files:

                    st.markdown("---")

                    st.subheader(f"📄 {file.name}")

                    file.seek(0)

                    pdf = read_structured_file(file)

                    pdf = prepare_for_spark(pdf)

                    if pdf.empty:
                        st.warning("No usable records found.")
                        continue

                    # Convert Pandas DataFrame to Spark DataFrame
                    spark_df = spark.createDataFrame(pdf)

                    # Register SQL view
                    view_name = "uploaded_data"

                    spark_df.createOrReplaceTempView(
                        view_name
                    )

                    # Basic statistics
                    total_records = spark_df.count()

                    total_columns = len(
                        spark_df.columns
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Total Records",
                        f"{total_records:,}"
                    )

                    col2.metric(
                        "Total Columns",
                        total_columns
                    )

                    # Display schema
                    with st.expander("View Spark Data Schema"):
                        spark_df.printSchema()
                        st.code(
                            spark_df.schema.simpleString()
                        )

                    # Display sample
                    st.write("Spark Data Preview")

                    st.dataframe(
                        spark_df.limit(100).toPandas(),
                        use_container_width=True
                    )

                    # -----------------------------
                    # Automatic Revenue Analysis
                    # -----------------------------

                    columns = spark_df.columns

                    amount_col = find_column(
                        columns,
                        [
                            "total_amount",
                            "order_total",
                            "grand_total",
                            "amount",
                            "total",
                            "revenue"
                        ]
                    )

                    quantity_col = find_column(
                        columns,
                        [
                            "quantity",
                            "qty"
                        ]
                    )

                    price_col = find_column(
                        columns,
                        [
                            "unit_price",
                            "price",
                            "selling_price"
                        ]
                    )

                    product_col = find_column(
                        columns,
                        [
                            "product",
                            "product_name",
                            "product_id",
                            "item"
                        ]
                    )

                    order_col = find_column(
                        columns,
                        [
                            "order_id",
                            "orderid",
                            "order_number"
                        ]
                    )

                    revenue_expression = None

                    if amount_col is not None:

                        revenue_expression = F.col(
                            amount_col
                        ).cast("double")

                    elif (
                        quantity_col is not None
                        and price_col is not None
                    ):

                        revenue_expression = (
                            F.col(quantity_col).cast("double")
                            *
                            F.col(price_col).cast("double")
                        )

                    # -----------------------------
                    # Order Analysis
                    # -----------------------------

                    if order_col is not None:

                        order_count = (
                            spark_df
                            .select(order_col)
                            .distinct()
                            .count()
                        )

                        st.metric(
                            "Unique Orders",
                            f"{order_count:,}"
                        )

                    # -----------------------------
                    # Revenue Analysis
                    # -----------------------------

                    if revenue_expression is not None:

                        analyzed_df = spark_df.withColumn(
                            "calculated_revenue",
                            revenue_expression
                        )

                        revenue = (
                            analyzed_df
                            .agg(
                                F.sum(
                                    "calculated_revenue"
                                ).alias("revenue")
                            )
                            .first()["revenue"]
                        )

                        st.metric(
                            "Total Revenue",
                            f"{revenue:,.2f}"
                            if revenue is not None
                            else "0.00"
                        )

                        # Product Analysis
                        if product_col is not None:

                            st.write(
                                "### Best-Selling Products by Revenue"
                            )

                            product_sales = (
                                analyzed_df
                                .groupBy(product_col)
                                .agg(
                                    F.sum(
                                        "calculated_revenue"
                                    ).alias("total_revenue")
                                )
                                .orderBy(
                                    F.desc("total_revenue")
                                )
                            )

                            product_result = (
                                product_sales
                                .limit(10)
                                .toPandas()
                            )

                            st.dataframe(
                                product_result,
                                use_container_width=True
                            )

                            if not product_result.empty:

                                st.bar_chart(
                                    product_result.set_index(
                                        product_col
                                    )["total_revenue"]
                                )

                    else:

                        st.warning(
                            "Revenue analysis was skipped. "
                            "The file needs a total amount column "
                            "or both quantity and unit price columns."
                        )

                    # -----------------------------
                    # Numeric Data Summary
                    # -----------------------------

                    st.write("### Numeric Data Statistics")

                    numeric_columns = [
                        field.name
                        for field in spark_df.schema.fields
                        if field.dataType.simpleString() in [
                            "double",
                            "bigint",
                            "int",
                            "float",
                            "smallint"
                        ]
                    ]

                    if numeric_columns:

                        st.dataframe(
                            spark_df.select(
                                numeric_columns
                            ).describe().toPandas(),
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "No numeric columns were detected."
                        )

                st.success(
                    "All readable files were processed by Apache Spark."
                )

        except Exception as error:

            st.error(
                f"Spark processing error: {error}"
            )

        finally:

            if spark is not None:
                spark.stop()

else:

    st.info(
        "Upload one or more files to start analyzing your data."
    )


# =====================================
# 9. Footer
# =====================================

st.divider()

st.caption(
    f"E-Commerce Analytics Platform | Merchant: {merchant} | "
    "Powered by Apache Spark"
)
