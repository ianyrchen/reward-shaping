import matplotlib.pyplot as plt

# Data
labels = ["SFT", "IPO"]
values = [0.3080, 0.375]

# Create bar plot
plt.bar(labels, values)

# Labels and title
plt.xlabel("Algorithm")
plt.ylabel("Pass@1")
plt.title("Pass@1 Comparison")

# Show plot
plt.show()