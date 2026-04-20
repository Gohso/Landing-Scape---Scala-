import os
import sys
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

spark = SparkSession.builder \
    .appName("Landscape_Prediction") \
    .master("local[*]") \
    .getOrCreate()


def _to_python_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def save_predictions_parquet(df, output_path):
    df = df.copy()

    for col in df.columns:
        df[col] = df[col].apply(_to_python_value)

    df_spark = spark.createDataFrame(df)
    df_spark.coalesce(1).write.mode("overwrite").parquet(output_path)

    print(f"Results saved to {output_path}")
    return df_spark