import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import time


df1 = pd.read_excel('./case_study1.xlsx')      # product dataset 
print(df1.head())

df2 = pd.read_excel('./case_study2.xlsx')    # cibil dataset
print(df2.head())

totalrows1 = df1.shape[0]
totalrows2 = df2.shape[0]

newrows  =  (df1.loc[df1['Age_Oldest_TL']!=-99999]).shape[0]
precentagenullforageoftl = 100-(newrows/df1.shape[0])*100      # very less null values 

df1 = df1.loc[df1['Age_Oldest_TL'] != -99999]    # removing rows with null value in age oldest tl col (i.e whose loan age in null )
# no more null values in this dataset for any column 

utilizationnull =  (df2[df2['PL_utilization']==-99999]).shape[0]
percetagenullforutilization = (utilizationnull/df2.shape[0])*100          # almost 86.5% means almost null in this column  



max_deliquicy_levelnull = (df2[df2['max_delinquency_level']==-99999]).shape[0]
percentagenullformaxdeliquincy = (max_deliquicy_levelnull / totalrows2 ) * 100


columns_to_be_removed = []    
   # removing the columns for which the no of null values in the columns is greater then or equal to 10000 
for col in range(df2.shape[1]):
    nullvalues = df2[df2.iloc[:,col]==-99999].shape[0]     # because imputing mean or median for those columns can be risky and can  change the distribution of the column 
    if (nullvalues > 10000) :
       columns_to_be_removed.append(df2.columns[col])
print(columns_to_be_removed)



df2.drop(columns=columns_to_be_removed,inplace=True);

df2;


# removing null rows that contain null 

for col in df2.columns:
     df2 = df2.loc[df2[col]!=-99999]
    
    
newrows2 = df2.shape[0]

percentageleft = (newrows2 / totalrows2)*100;      # 81% data is left 



# merging both the data sets (inner ) 

df  = pd.merge(df1,df2,how='inner',left_on=['PROSPECTID'],right_on=['PROSPECTID'])

rowsinmerged = df.shape[0]

df2.isnull().sum(axis=0)
    

categorical_cols = []

for col in df.columns:
    if (df[col].dtype=='object'):
        categorical_cols.append(col)

df['last_prod_enq2'].value_counts()      # last product(consumerLoan,Personal Loan, credit card etc total 6 counts)  enquiry
    
Numerical_cols = []
for col in df.columns:
    if (col not in categorical_cols) : 
        Numerical_cols.append(col)

from scipy.stats import chi2_contingency;

# checking relationship b/w maritial status and approved flag 
pd.crosstab(df['MARITALSTATUS'],df['Approved_Flag']).plot(kind= 'bar')


cols_with_no_association_with_approval = []
for col in categorical_cols:        # if pval <= alpha(0.05) 5% means the cols are  associated  and will  take into dataset 
    if col=='Approved_Flag':   
        continue
    chi2,pval,_,_  = chi2_contingency(pd.crosstab(df[col],df['Approved_Flag']))
    print(col , "---->", pval )
    if (pval > 0.05) :
        cols_with_no_association_with_approval.append(col)

# all cols p val <= 0.05 means 
# all are associated with approved flag columns 



Numerical_cols.remove('PROSPECTID');      # don't need to find association with prospectid col 





from statsmodels.stats.outliers_influence import variance_inflation_factor

# checking multicollinearity if vif >= 6 means moderate multicollinearity and col can be predicted by other columns 

numerical_dataset = df[Numerical_cols]
total_col_in_numerical = numerical_dataset.shape[1]
column_to_kept = []
column_index = 0
predictable_cols = []

for i in range(0,total_col_in_numerical):
    vif = variance_inflation_factor(numerical_dataset,column_index)     # sequential multicollinearity because we are using the dataset from which we remove the col which are predictable before  
    print (column_index," ",Numerical_cols[i],'----> ', vif)
    if (vif<=6):
        column_to_kept.append(Numerical_cols[i])
        column_index = column_index+1
    else :
        numerical_dataset = numerical_dataset.drop([Numerical_cols[i]],axis=1)
        predictable_cols.append(Numerical_cols[i])






# Now we will check the relationship association of each independent numerical input feature with output approved_flag col using annova test 




from scipy.stats import f_oneway;       ## one way anova

columnWithRelationWithOutput = []
for col in column_to_kept:
    group_p1 = [val for val,cat in zip(df[col],df['Approved_Flag']) if cat=='P1' ]
    group_p2 = [val for val,cat in zip(df[col],df['Approved_Flag']) if cat=='P2' ]
    group_p3 = [val for val,cat in zip(df[col],df['Approved_Flag']) if cat=='P3' ]
    group_p4 = [val for val,cat in zip(df[col],df['Approved_Flag']) if cat=='P4' ]
    
    f_statistic,p_val = f_oneway(group_p1,group_p2,group_p3,group_p4)
        
    if p_val <= 0.05 : 
        columnWithRelationWithOutput.append(col)

for col in df.columns:
    if (col in categorical_cols): 
        continue
    elif (col in columnWithRelationWithOutput):
        continue;
    else :
        df.drop(col,inplace=True,axis=1);






## checking classes for each  categorical columns 

for col in categorical_cols:
    print(f"for {col} unique values are {df[col].unique()} ")



## education can only be ordinal encoded  ( either with domain knowledge or by businness team  )
# 1 ssc 
# 2 12th 
# 3 graduate 
# 3 undergraduate 
# 4 post graduate
# 1 others 
# 3 professional


df.loc[df['EDUCATION']=='12TH','EDUCATION']  = 2
df.loc[df['EDUCATION']=='SSC','EDUCATION']=1
df.loc[df['EDUCATION']=='GRADUATE','EDUCATION']= 3
df.loc[df['EDUCATION']=='POST-GRADUATE','EDUCATION'] = 4
df.loc[df['EDUCATION']=='UNDER GRADUATE','EDUCATION'] = 3
df.loc[df['EDUCATION']=='OTHERS','EDUCATION']= 1
df.loc[df['EDUCATION']=='PROFESSIONAL','EDUCATION']= 3


df['EDUCATION'].value_counts()
categorical_cols.remove('EDUCATION')
categorical_cols.remove('Approved_Flag')

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


transformer = ColumnTransformer(transformers =[('ohe',OneHotEncoder(sparse_output=False),['MARITALSTATUS', 'GENDER', 'last_prod_enq2', 'first_prod_enq2'])],remainder='passthrough')
transformer.set_output(transform='pandas')
colTransDf = transformer.fit_transform(df)


colTransDf.info()

colTransDf.columns =  colTransDf.columns.str.split("__").str[-1]

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_fscore_support


colTransDf.info()
## Random Forest 
cols = colTransDf.columns

arr = colTransDf.fillna(0).to_numpy()

arr = arr.astype(int)

colTransDf = pd.DataFrame(arr, columns=cols)

colTransDf = colTransDf.astype("Int64")





colTransDf.info()

    

colTransDf['Approved_Flag'].value_counts()

    
    
y = colTransDf['Approved_Flag']
    
x = colTransDf.drop('Approved_Flag',axis=1)


## Random forest Classifier 

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42);
rfc  = RandomForestClassifier(n_estimators=200,random_state=42)
rfc.fit(x_train, y_train)
ypred = rfc.predict(x_test)
print("accuracy is ",accuracy_score(y_test,ypred))

precision_score_rf , recall_score_rf,f1_score_rf,_ = precision_recall_fscore_support(y_test, ypred)


for i , v in enumerate(['p1','p2','p3','p4']):
    print(f"class { v} ") 
    print(f"precision {precision_score_rf[i]}")
    print(f"recall {recall_score_rf[i]}")
    print(f"f1 score {f1_score_rf[i]}")
    


# Logistic Regression and xgboost 
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

y = le.fit_transform(y)

x.dtypes

x['EDUCATION'] = x['EDUCATION'].astype('Int64')

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)


from sklearn.linear_model import LogisticRegression
import xgboost as xgb

lr = LogisticRegression()
lr.fit(x_train,y_train)
y_pred = lr.predict(x_test)
print("accuracy is ",accuracy_score(y_test, y_pred))



########


xgb_classifier = xgb.XGBClassifier(objective='multi:softmax',num_class=4)

xgb_classifier.fit(x_train,y_train)
ypred_xgb = xgb_classifier.predict(x_test)

accuracy_xgb = accuracy_score(y_test, ypred_xgb)

print("accuracy of xgb is ",accuracy_xgb)

precision_score_xgb,recall_score_xgb,f1_score_xgb,_= precision_recall_fscore_support(y_test, ypred_xgb)

for i , v in enumerate(['p1','p2','p3','p4']):
    print(f"class { v} ") 
    print(f"precision {precision_score_xgb[i]}")
    print(f"recall {recall_score_xgb[i]}")
    print(f"f1 score {f1_score_xgb[i]}")
    


# decision Tree 


from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier()

dt.fit(x_train,y_train)

y_pred_dt = dt.predict(x_test)

print ( "accuracy for decision tree is ",accuracy_score(y_test, y_pred_dt))


precision_score_dt,recall_score_dt,f1_score_dt,_= precision_recall_fscore_support(y_test, y_pred_dt)

for i , v in enumerate(['p1','p2','p3','p4']):
    print(f"class { v} ") 
    print(f"precision {precision_score_dt[i]}")
    print(f"recall {recall_score_dt[i]}")
    print(f"f1 score {f1_score_dt[i]}")
    
    
# xg boost was better of all 
    
param_grid = {
    'colsample_bytree':[0.1,0.3,0.5,0.7,0.9],
    'learning_rate':[0.001,0.01,0.1,1],
    'max_depth':[3,5,8,10],
    'alpha':[1,10,100],
    'n_estimators':[10,50,100]
}
index = 0


answer_grid = {
    'combination':[],
    'train_accuracy':[],
    'test_accuracy':[],
    'colsample_bytree':[],
    'learning_rate':[],
    'max_depth':[],
    'alpha':[],
    'n_estimators':[]
}




for colsample_bytree in param_grid['colsample_bytree']:
    for learning_rate in param_grid['learning_rate']:
        for max_depth in param_grid['max_depth']:
            for alpha in param_grid['alpha']:
                for n_estimators in param_grid['n_estimators']:
                    index = index+1;
                    model = xgb.XGBClassifier(objective='multi:softmax',num_class=4,colsample_bytree=colsample_bytree,learning_rate=learning_rate,
                                              max_depth=max_depth,alpha=alpha,
                                              n_estimators=n_estimators
                                              )
                    model.fit(x_train,y_train)
                    
                    y_pred_test_tuned = model.predict(x_test);
                    y_pred_train_tuned = model.predict(x_train);
                    
                    test_accuracy = accuracy_score(y_test, y_pred_test_tuned)
                    train_accuracy = accuracy_score(y_train, y_pred_train_tuned)
                    answer_grid['combination'].append(index)
                    answer_grid['train_accuracy'].append(train_accuracy)
                    answer_grid['test_accuracy'].append(test_accuracy)
                    answer_grid['colsample_bytree'].append(colsample_bytree)
                    answer_grid['learning_rate'].append(learning_rate)
                    answer_grid['max_depth'].append(max_depth)
                    answer_grid['alpha'].append(alpha)
                    answer_grid['n_estimators'].append(n_estimators)
                   
                    
                    print(f"combination index {index} ")
                    print(f"colsample_bytree {colsample_bytree} , learning rate = {learning_rate} , max depth = {max_depth} , alpha = {alpha} , n estimators = {n_estimators} ")
                    print(f"test accuracy  {test_accuracy} ")
                    print(f"train accuracy  {train_accuracy} ")

                    print()
                    print()
                 
   
resultOfHyperParameterTuning = pd.DataFrame(answer_grid)

resultOfHyperParameterTuning.to_excel('resultofHyperParamter.xlsx')

from sklearn.model_selection import GridSearchCV

gscv = GridSearchCV(estimator=xgb.XGBClassifier(), param_grid=param_grid,cv=2,verbose=True)


gscv.fit(x_train,y_train)




unseen = pd.read_excel('Unseen_Dataset.xlsx')


columnsKept = list(df.columns)
columnsKept.remove('Approved_Flag')
unseen = unseen.loc[:,columnsKept]

unseen.loc[unseen['EDUCATION']=='12TH','EDUCATION']  = 2
unseen.loc[unseen['EDUCATION']=='SSC','EDUCATION']=1
unseen.loc[unseen['EDUCATION']=='GRADUATE','EDUCATION']= 3
unseen.loc[unseen['EDUCATION']=='POST-GRADUATE','EDUCATION'] = 4
unseen.loc[unseen['EDUCATION']=='UNDER GRADUATE','EDUCATION'] = 3
unseen.loc[unseen['EDUCATION']=='OTHERS','EDUCATION']= 1
unseen.loc[unseen['EDUCATION']=='PROFESSIONAL','EDUCATION']= 3


transformer2 = ColumnTransformer(transformers =[('ohe',OneHotEncoder(sparse_output=False),['MARITALSTATUS', 'GENDER', 'last_prod_enq2', 'first_prod_enq2'])],remainder='passthrough')
transformer2.set_output(transform='pandas')
unseen_transformed = transformer.fit_transform(unseen)


unseen_transformed.info()

unseen_transformed.columns =  unseen_transformed.columns.str.split("__").str[-1]
        
unseen_transformed['EDUCATION'] = unseen_transformed['EDUCATION'].astype('Int64')
        

        
model = xgb.XGBClassifier(objective='multi:softmax',num_class=4,colsample_bytree=0.9,learning_rate=1,max_depth=3,alpha=10,n_estimators=100)


model.fit(x_train,y_train)

y_pred_unseen = model.predict(unseen_transformed)


unseen['Target_variable'] = y_pred_unseen

unseen.to_excel('final_unseen_prediction.xlsx',index=False)


import pickle

pickle.dump(model,open('credit_risk_analysis.sav','wb'))

loadModel = pickle.load(open('credit_risk_analysis.sav','rb'))

q = x_train[:10]

loadModel.predict(q)



from sklearn.pipeline import Pipeline




        

        
