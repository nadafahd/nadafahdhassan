#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


df=pd.read_csv("D:\YoutubeCommentsDataSet.csv")
df.head()


# In[4]:


df['apple']=df['Comment'].apply(lambda x:1 if x=='apple' else 0)
df


# In[5]:



dataset =df.drop('Comment',axis='columns')
dataset


# In[6]:


df.groupby('Comment').describe()


# In[7]:


from sklearn.model_selection import train_test_split
train,test = train_test_split(dataset)
train.shape


# In[12]:


from sklearn.feature_extraction.text import CountVectorizer


# In[20]:


vectorizer = CountVectorizer()
train_vector =vectorizer.fit_transform(Comment)
train_vector.toarray()


# In[ ]:


from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB()
model.fit(train_vector,train.Comment)


# In[ ]:


test_vector= vectorizer.fit_transform(test.Message.values)
test_vector.toarray()


# In[ ]:


emails =[
    'Hey moan, can we get together to watch footbal game tomorrow?'
    
]
emails_vector = vectorizer.transform(emails)
emails_vecto


# In[11]:


model.predict(Comment)


# In[ ]:




