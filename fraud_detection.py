import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

df=pd.read_csv('excel/creditcard.csv')
print(df.info())
print("Checking for non null counts")
print(df.isnull().sum())
print("There are no null values now")
print(df['Class'].value_counts(normalize=True))
print("Compare Fraud vs Normal Amounts")
print(df.groupby('Class')['Amount'].describe())
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
features = df.columns.drop(['Class', 'Amount', 'Time'])
from sklearn.ensemble import IsolationForest

iso = IsolationForest(
    n_estimators=100,
    contamination=0.0017,
    random_state=42
)

df['anomaly'] = iso.fit_predict(df[features])
df['anomaly'] = df['anomaly'].map({1: 0, -1: 1})
print(confusion_matrix(df['Class'], df['anomaly']))
print(classification_report(df['Class'], df['anomaly']))

import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x=df['anomaly'])
plt.title("Detected Fraud vs Normal")
plt.show()
sns.boxplot(x='Class', y='Amount', data=df)
plt.title("Amount vs Fraud")
plt.show()
