import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
data=pd.read_csv('data.csv')
data.shape    #The dataset has 41188 rows and 21  

data.head()

data.shape

data.columns

data.isna().sum()

data.describe()

# categorical variables
data['job'].unique()

data['education'].unique()

# basic has 3 brekup so it can be combined together

data['education']=np.where(data['education']=='basic.4y','basic',data['education'])
data['education']=np.where(data['education']=='basic.9y','basic',data['education'])
data['education']=np.where(data['education']=='basic.6y','basic',data['education'])

data['education'].unique()
data['education'].unique()

data['y'].value_counts(normalize=False)
data['y'].value_counts(normalize=True)

data.groupby('y').mean()

data.groupby('job').mean()

pd.crosstab(data.job,data.y).plot(kind='bar')
plt.title('Term deposit purchases around job title')
plt.ylabel('purchases')

# maritial status Vs Sale of Term deposit

pd.crosstab(data.marital,data.y).plot(kind='bar')

pd.crosstab(data.education,data.y).plot(kind='bar',stacked=True)
plt.ylabel


cat_vars=['job','marital','education','default','housing','loan','contact','month','day_of_week','poutcome']

for var in cat_vars:
    cat_list='var'+'_'+var
    cat_list=pd.get_dummies(data[var],prefix=var)
    data1=data.join(cat_list)
    data=data1
    
cat_vars=['job','marital','education','default','housing','loan','contact','month','day_of_week','poutcome']
data_vars=data.columns.values.tolist()
to_keep=[i for i in data_vars if i not in cat_vars]
    

data_final=data[to_keep]
data_final.columns.values


data_final.columns

data_final.head()


X=data_final.loc[:,data_final.columns !='y'] # removing the Y variable from X
Y=data_final.loc[:,data_final.columns=='y'] # taking only the predictor into Y


from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split


OS = SMOTE(random_state=100)

X_Train, X_Test, Y_Train, Y_Test = train_test_split(X,Y,test_size=0.2,random_state=100)


columns=X_Train.columns


OS_data_X,OS_data_Y=OS.fit_sample(X_Train, Y_Train)
OS_data_X= pd.DataFrame(data=OS_data_X,columns=columns)
OS_data_Y=pd.DataFrame(data=OS_data_Y,columns=['Y'])


len(OS_data_X) # data in X


OS_data_Y.value_counts()











