import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier 

import warnings
warnings.filterwarnings('ignore')

heart = pd.read_csv('Heart.csv')
heart['AHD'] = 1*(heart['AHD'] == "Yes")
# print(heart.shape)
heart_train, heart_val = train_test_split(heart, train_size = 0.75, random_state = 109)
# print(heart_train.shape, heart_val.shape)
x_train = heart_train[['Age']].values
y_train = heart_train['AHD'].values

knn20 = KNeighborsClassifier(n_neighbors=20)
knn20.fit(x_train , y_train)
yhat20_class = knn20.predict(x_train)
yhat20_prob = knn20.predict_proba(x_train)
# print(yhat20_class[1:10])
# print(yhat20_prob[1:10])

logit1 = LogisticRegression(penalty=None, max_iter = 1000)
logit1.fit(x_train, y_train)
print("Logistic Regression Estimated Betas (B0,B1):",logit1.intercept_,logit1.coef_)
logit1.predict_proba([[60]])

x_val = heart_val[['Age']].values
y_val = heart_val['AHD'].values
knn20_train_accuracy = knn20.score(x_train, y_train)
knn20_val_accuracy = knn20.score(x_val, y_val)
logit_train_accuracy = logit1.score(x_train, y_train)
logit_val_accuracy = logit1.score(x_val, y_val)
print("k-NN Train & Validation Accuracy:", knn20_train_accuracy, knn20_val_accuracy)
print("Logisitic Train & Validation Accuracy:", logit_train_accuracy, logit_val_accuracy)
x = np.linspace(np.min(heart[['Age']])-10, np.max(heart[['Age']])+10, 200).reshape(-1, 1)

yhat_class_knn20 = knn20.predict(x)
yhat_prob_knn20 = knn20.predict_proba(x)[:,1]
yhat_class_logit = logit1.predict(x)
yhat_prob_logit = logit1.predict_proba(x)[:,1]

plt.plot(x_train, y_train, 'o' ,alpha=0.1, label='Train Data')
plt.plot(x_val, 0.94*y_val+0.03, 'o' ,alpha=0.1, label='Validation Data')
plt.plot(x, yhat_class_knn20, label='knn20 Classifications')
plt.plot(x, yhat_prob_knn20, label='knn20 Probabilities')
plt.plot(x, yhat_class_logit, label='logit1 Classifications')
plt.plot(x, yhat_prob_logit, label='logit1 Probabilities')
plt.legend(loc=(0.05,0.45))
plt.xlabel("Age")
plt.ylabel("Heart disease (AHD)")
plt.show()

# print(knn20.predict_proba(x)[:,1])
