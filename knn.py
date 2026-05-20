import pandas as pd
from data_loader import load_normalized_data
import numpy as np

class KNN:
    def list_distance(self,list_a,list_b):
        array_a = np.array(list_a)
        array_b = np.array(list_b)
        return np.mean(array_a - array_b)
    def __init__(self,n_neighbors = 5):
        self.n_neighbors = n_neighbors
    def fit(self, X, y):
        self.X = X
        self.y = y
        return self
    def predict(self, tests):
        predictions = []
        for test in tests:
            train_line_index = 0
            distances_to_test = {}
            for train_val in self.X:
                distances_to_test[train_line_index]= self.list_distance(test,train_val)
                train_line_index+=1
            neighbors =  sorted(distances_to_test,key=distances_to_test.get,reverse=True)[:self.n_neighbors]
            vote = [self.y[index] for index in neighbors]
            most_occuring_target = max(set(vote),key=vote.count)
            predictions.append(most_occuring_target)
        return predictions
                
                    