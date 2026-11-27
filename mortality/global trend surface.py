import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# =========================
# 1. 读取死亡率数据
# =========================
df = pd.read_excel(r"C:\Users\24495\Desktop\experiment\mortality.xlsx")  # 格式：Year, Age, qx

# =========================
# 2. 训练集/测试集划分
# =========================
train_df = df[
    (df['Year'].between(2015, 2018))
    & (df['Age'] < 85)
]

test_df = df[
    (df['Year'].between(2019, 2024))
    & (df['Age'] < 85)
]

# =========================
# 3. 准备特征
# 使用 log(qx) 拟合
# =========================
X_train = train_df[['Age', 'Year']].copy()
X_train['Age2'] = X_train['Age']**2
y_train = np.log(train_df['qx'].values)

# =========================
# 4. 拟合线性回归模型
# log(qx) = beta0 + beta1*Age + beta2*Age^2 + beta3*Year
# =========================
model = LinearRegression()
model.fit(X_train[['Age','Age2','Year']], y_train)

# =========================
# 5. 对测试集预测
# =========================
X_test = test_df[['Age','Year']].copy()
X_test['Age2'] = X_test['Age']**2
y_pred_log = model.predict(X_test[['Age','Age2','Year']])
y_pred = np.exp(y_pred_log)

test_df['qx_pred'] = y_pred
test_df['residual'] = test_df['qx'] - test_df['qx_pred']

# =========================
# 6. 输出残差数据到 CSV
# =========================
test_df.to_csv("residuals_2019_2024.csv", index=False)
print("残差数据已输出到 residuals_2019_2024.csv")

# =========================
# 7. 绘制残差热力图
# =========================
pivot = test_df.pivot(index='Year', columns='Age', values='residual')

plt.figure(figsize=(12,6))
sns.heatmap(pivot, cmap='RdBu_r', center=0, cbar_kws={'label':'Residual (qx - qx_hat)'})
plt.title("Mortality Residual Heatmap 2019-2024")
plt.xlabel("Age")
plt.ylabel("Year")
plt.tight_layout()
plt.show()