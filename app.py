import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression

# Generate dataset (10 students, 5 subjects)
np.random.seed(42)
scores = np.random.randint(40, 100, (10, 5))

subjects = ["Maths", "Science", "History", "English", "Geography"]

print("\n===== STUDENT DATASET =====")
print(scores)

# --------------------------------------------------
# 1. Average Score per Subject
# --------------------------------------------------
avg_subject = np.mean(scores, axis=0)
print("\nAverage Score per Subject:")
for i, sub in enumerate(subjects):
    print(f"{sub}: {avg_subject[i]:.2f}")

# --------------------------------------------------
# 2. Top & Lowest Student
# --------------------------------------------------
avg_student = np.mean(scores, axis=1)
print("\nTop Student Average:", np.max(avg_student))
print("Lowest Student Average:", np.min(avg_student))

# --------------------------------------------------
# 3. Pass Rate (>=60)
# --------------------------------------------------
pass_rate = np.sum(scores >= 60, axis=0) / scores.shape[0] * 100
print("\nPass Rate per Subject:")
for i, sub in enumerate(subjects):
    print(f"{sub}: {pass_rate[i]:.2f}%")

# --------------------------------------------------
# 4. Correlation Matrix
# --------------------------------------------------
corr = np.corrcoef(scores, rowvar=False)
print("\nCorrelation Matrix:\n", corr)

plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, xticklabels=subjects, yticklabels=subjects)
plt.title("Correlation Heatmap")
plt.show()

# --------------------------------------------------
# 5. Standard Deviation
# --------------------------------------------------
std_dev = np.std(scores, axis=0)
print("\nStandard Deviation per Subject:")
for i, sub in enumerate(subjects):
    print(f"{sub}: {std_dev[i]:.2f}")

# --------------------------------------------------
# 6. Trend Analysis (Semester Simulation)
# --------------------------------------------------
semester_avg = np.mean(scores, axis=1)

plt.plot(semester_avg, marker='o')
plt.title("Student Performance Trend")
plt.xlabel("Student Index")
plt.ylabel("Average Score")
plt.grid()
plt.show()

# --------------------------------------------------
# 7. Z-Test (Hypothesis Testing)
# --------------------------------------------------
sample_mean = np.mean(scores)
z = (sample_mean - 50) / (10 / np.sqrt(len(scores)))

print("\nZ-score:", z)

if z > 1.645:
    print("Reject Null Hypothesis")
else:
    print("Accept Null Hypothesis")

# --------------------------------------------------
# 8. Linear Regression (Trend)
# --------------------------------------------------
X = np.arange(len(semester_avg)).reshape(-1,1)
y = semester_avg

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

plt.scatter(X, y)
plt.plot(X, y_pred)
plt.title("Regression Trend")
plt.show()

# --------------------------------------------------
# 9. Data Cleaning Example
# --------------------------------------------------
arr = np.array([[10, 20, np.nan], [30, 40, 50]])
col_mean = np.nanmean(arr, axis=0)
inds = np.where(np.isnan(arr))
arr[inds] = np.take(col_mean, inds[1])

print("\nCleaned Array:\n", arr)

# --------------------------------------------------
# 10. Summary Metrics
# --------------------------------------------------
print("\nOverall Mean:", np.mean(scores))
print("Overall Sum:", np.sum(scores))
print("Overall Shape:", scores.shape)

print("\n===== EXPERIMENT COMPLETED =====")