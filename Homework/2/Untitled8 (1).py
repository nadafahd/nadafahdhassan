#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np


# In[3]:


df = pd.read_csv("D:\\synthetic_dna_dataset.csv")
df


# In[4]:


df.bedrooms.median()


# In[5]:


df.bedrooms = df.bedrooms.fillna(df.bedrooms.median())
df


# In[ ]:


x=df.drop('price',axis='columns')
x


# In[ ]:


y=df.price
y


# In[ ]:


from sklearn import linear_model
model=linear_model.LinearRegression()
model.fit(x,y)


# In[ ]:


y_predict=model.predict([[3300,8,18]])
y_predict


# In[ ]:


model.coef_


# In[ ]:


model.intercept_

