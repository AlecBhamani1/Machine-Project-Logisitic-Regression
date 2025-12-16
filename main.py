'''
Important!
Enter your full name (as it appears on Canvas) and NetID.  
If you are working in a group (maximum of 4 members), include the full names and NetIDs of all your partners.  
If you're working alone, enter `None` for the partner fields.
'''

'''
Project: MP8
Student 1: <Alec Bhamani>, <abhamani>
Student 2: <None>, <None>
Student 3: <None>, <None>
Student 4: <None>, <None>
'''

# Add imports used throughout the project here
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class UserPredictor:

    
    def __init__(self):
        self.pipeline = Pipeline([('scaler', StandardScaler()),('classifier', LogisticRegression(max_iter=320, random_state=32))])
        self.xcols = None 
        
        
        
        
    
    def add_logs_as_features(self, users_df, logs_df):
        result_df = users_df.copy()
        
        if len(logs_df) > 0:
            total_seconds = logs_df.groupby('user_id')['seconds'].sum()
            page_count = logs_df.groupby('user_id').size()
            laptop_visits = logs_df[logs_df['url'].str.contains('laptop', case=False, na=False)]
            visited_laptop = laptop_visits.groupby('user_id').size()
            laptop_seconds = laptop_visits.groupby('user_id')['seconds'].sum()
            avg_seconds = logs_df.groupby('user_id')['seconds'].mean()
            
            result_df['total_seconds'] = result_df['user_id'].map(total_seconds).fillna(0)
            result_df['page_count'] = result_df['user_id'].map(page_count).fillna(0)
            result_df['visited_laptop'] = result_df['user_id'].map(visited_laptop).fillna(0)
            result_df['laptop_seconds'] = result_df['user_id'].map(laptop_seconds).fillna(0)
            result_df['avg_seconds_per_page'] = result_df['user_id'].map(avg_seconds).fillna(0)
        else:
            result_df['total_seconds'] = 0
            result_df['page_count'] = 0
            result_df['visited_laptop'] = 0
            result_df['laptop_seconds'] = 0
            result_df['avg_seconds_per_page'] = 0
        
        return result_df
    
    
    
    
    
    
    def prepare_features(self, users_df, logs_df):
        df = self.add_logs_as_features(users_df, logs_df)

        feature_cols = ['past_purchase_amt', 'total_seconds', 'page_count', 'visited_laptop', 'laptop_seconds', 'avg_seconds_per_page', 'age']
        
        
        
        return df[feature_cols]
    
    
    
    
    
    def fit(self, train_users, train_logs, train_y):

        X_train = self.prepare_features(train_users, train_logs)
        self.xcols = X_train.columns.tolist()
        
        y_train = train_y['y'].values
        
        self.pipeline.fit(X_train, y_train)
        
   
    
    
    
    
    def predict(self, test_users, test_logs):

        X_test = self.prepare_features(test_users, test_logs)
        for col in self.xcols:
            if col not in X_test.columns:
                X_test[col] = 0
        
        X_test = X_test[self.xcols]
        predictions = self.pipeline.predict(X_test)
        return predictions