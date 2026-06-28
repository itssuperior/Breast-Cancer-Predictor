import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("diabetes.csv")

data["Outcome"].value_counts().plot(kind="bar")

plt.title("Diabetes Distribution")

plt.show()