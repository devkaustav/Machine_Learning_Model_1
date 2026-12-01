Project Overview & Introduction
The Class 11 Academic Stream & Subject Combination Recommendation Model is a supervised machine learning solution built in Python to assist students transitioning from Class 10 to Class 11. Rather than relying solely on a single board exam result, this model analyzes a student's longitudinal academic performance from Class 5 through Class 10 to identify consistent subject-area strengths and recommend both an ideal academic stream and an optimal three-subject combination.


Development Notes:

# Weights for the final stream score
WEIGHT_MEAN = 0.45          # overall average
WEIGHT_RECENT = 0.30        # Class 9 & 10 performance
WEIGHT_CONSISTENCY = 0.15   # lower std = more consistent
WEIGHT_TREND = 0.10         # improving trend is good

Why these specific numbers?
I chose them based on common educational logic + practical experience in academic recommendation systems:
Overall Average (45%)
Most important.
A student who has been good for 6 years is generally more reliable than someone who suddenly scored high only in Class 10.

Recent Performance (30%)
Class 9 & 10 are closest to Class 11.
Gives significant importance to current ability without ignoring the past.

Consistency (15%)
Helps distinguish between a student who scores 90±5 every year vs someone who scores 70 one year and 95 the next.
Useful, but not as critical as the actual score level.

Trend (10%)
Small bonus for improvement.
Kept low because a consistently high scorer (even with a slight drop) is still better than a low scorer who is improving.
   

What is Standard Deviation?Standard Deviation (SD) measures how spread out the marks are from the average.
Low SD → marks are consistent (close to the average)
High SD → marks are fluctuating a lot
In our model we used it to calculate Consistency:

consistency = 100 - standard_deviation
Higher consistency score = more stable performance.
How Standard Deviation is Calculated (Step-by-step)Let’s take Math marks of Atanu as an example:
Class => Math Score |
5 => 89 
6 => 98
7 => 65
8 => 96
9 => 100
10 =>99
Step 1: Calculate the Mean (Average):
Mean = (89 + 98 + 65 + 96 + 100 + 99)/6 = 547/6 = 91.17

Step 2: Find the deviation of each score from the mean
Score => Deviation(Score − Mean) => Squared Deviation 
 89 => 89 − 91.17 = −2.17 =>  4.71
 98 => 98 − 91.17 = 6.83 => 46.65
 65 => 65 − 91.17 = −26.17 => 684.87
 96 => 96 − 91.17 = 4.83 => 23.33
 100 => 100 − 91.17 = 8.83 => 77.97
 99 => 99 − 91.17 = 7.83 => 61.31

Step 3: Calculate Variance: Variance = Average of the squared deviations
Variance = (4.71 + 46.65 + 684.87 + 23.33 + 77.97 + 61.31)/6 = 898.84/6 ≈ 149.81

Step 4: Standard Deviation:
Standard Deviation = sqrt of Variance i.e. _/149.81 ≈ 12.24

consistency = max(0, 100 - std)
For Math:
SD ≈ 12.24
Consistency ≈ 100 − 12.24 = 87.76
This means Math performance is fairly consistent.

Here’s the Python code for calculating Standard Deviation, with examples using the Math scores.
Method 1: Manual Calculation (Step-by-step)
scores = [89, 98, 65, 96, 100, 99]   # Math marks

# Step 1: Mean
mean = sum(scores) / len(scores)
print(f"Mean: {mean:.2f}")

# Step 2: Squared differences from mean
squared_diffs = [(x - mean) ** 2 for x in scores]
print(f"Squared differences: {squared_diffs}")

# Step 3: Variance (Population)
variance = sum(squared_diffs) / len(scores)
print(f"Variance: {variance:.2f}")

# Step 4: Standard Deviation
std_dev = variance ** 0.5
print(f"Standard Deviation: {std_dev:.2f}")

Method 2: Using NumPy (Recommended)
import numpy as np

scores = [89, 98, 65, 96, 100, 99]

# Population Standard Deviation (ddof=0) → what we used in the model
std_population = np.std(scores)              # or np.std(scores, ddof=0)
print(f"Population Std: {std_population:.2f}")

# Sample Standard Deviation (ddof=1)
std_sample = np.std(scores, ddof=1)
print(f"Sample Std: {std_sample:.2f}")

Method 3: Using Pandas (as used in our model)
import pandas as pd

df = pd.read_csv("student_marks.csv")

# Population standard deviation
std = df["score_math"].std(ddof=0)
print(f"Math Std Dev: {std:.2f}")

# Consistency score used in the model
consistency = max(0, 100 - std)
print(f"Consistency: {consistency:.2f}")

How it was used in our Stream Recommendation Model
series = df["score_math"].dropna()
mean_score = series.mean()
std = series.std(ddof=0)         # Population standard deviation
consistency = max(0, 100 - std)  # Higher = more consistent