import pandas as pd  
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = pd.read_csv("data.csv")

y = data[["extension"]]
x = data[["load"]]

plt.scatter(x, y)
plt.xlabel("load")
plt.ylabel("extension")
plt.title("Linear Regression")
plt.show()

model = LinearRegression()
model.fit(x,y)

new_extension = model.predict([[55]])
print(new_extension)