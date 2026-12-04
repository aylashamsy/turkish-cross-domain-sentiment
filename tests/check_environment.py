import sys
import platform

import tensorflow as tf
import numpy as np
import pandas as pd
import sklearn
import matplotlib
import seaborn
import datasets
import joblib

print("=" * 55)
print("PROJECT ENVIRONMENT CHECK")
print("=" * 55)

print("Python:", sys.version)
print("Platform:", platform.platform())
print("Python executable:", sys.executable)

print("\nLIBRARY VERSIONS")
print("-" * 55)

print("TensorFlow:", tf.__version__)
print("Keras:", tf.keras.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Seaborn:", seaborn.__version__)
print("Datasets:", datasets.__version__)
print("Joblib:", joblib.__version__)

print("\nHARDWARE CHECK")
print("-" * 55)

cpus = tf.config.list_physical_devices("CPU")
gpus = tf.config.list_physical_devices("GPU")

print("CPU devices:", cpus)
print("GPU devices:", gpus)

if gpus:
    print("GPU is available.")
else:
    print("GPU is not available. CPU will be used.")

print("\nTENSORFLOW TEST")
print("-" * 55)

a = tf.constant([[1.0, 2.0]])
b = tf.constant([[3.0], [4.0]])

result = tf.matmul(a, b)

print("Matrix multiplication result:", result.numpy())

assert result.numpy()[0, 0] == 11.0

print("\nEnvironment check completed successfully.")
print("=" * 55)