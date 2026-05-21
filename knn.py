import pandas as pd
from data_loader import load_normalized_data
import numpy as np
from tqdm import tqdm

class KNN:
    
    def __init__(self,n_neighbors = 5):
        self.n_neighbors = n_neighbors
        
    def tp_target(self, target, prediction, test):
        target_mask = np.full(len(prediction),target)
        array_result = (np.array(prediction) == np.array(test)) & (np.array(prediction) == target_mask)
        return np.sum(array_result==True)
    
    def fp_target(self,target, prediction, test):
        target_mask = np.full(len(prediction),target)
        array_result = (np.array(prediction) != np.array(test)) & (np.array(prediction) == target_mask)
        return np.sum(array_result==True)
    def fn_target(self,target, prediction, test):
        target_mask = np.full(len(prediction),target)
        array_result = (np.array(prediction) != np.array(test)) & (np.array(test) == target_mask)
        return np.sum(array_result==True)
    
    def list_distance(self,list_a,list_b):
        array_a = np.array(list_a)
        array_b = np.array(list_b)
        return (np.sum((array_a - array_b)**2))**(1/2)
    
    def precision_target(self, target, prediction, test):
        tp =self.tp_target(target,prediction,test)
        fp = self.fp_target(target,prediction,test)
        return tp/(tp+fp)
        
    def recall_target(self,target, prediction, test):
        tp =self.tp_target(target,prediction,test)
        fn = self.fn_target(target,prediction,test)
        return tp/(tp+fn)
    
    def f1_score(self,prediction, test):
        nb_zero_target = np.sum(test==0)
        nb_one_target = np.sum(test==1)
        nb_two_target = np.sum(test==2)
        weighted_precision = self.precision_target(0,prediction,test)*(nb_zero_target/len(prediction))+  self.precision_target(1,prediction,test)*(nb_one_target/len(prediction))+ self.precision_target(2,prediction,test)*(nb_two_target/len(prediction))
        weighted_recall = self.recall_target(0,prediction,test)*(nb_zero_target/len(prediction))+  self.recall_target(1,prediction,test)*(nb_one_target/len(prediction))+ self.recall_target(2,prediction,test)*(nb_two_target/len(prediction))
        return 2*weighted_precision*weighted_recall/(weighted_recall+weighted_precision)
    
    def fit(self, X, y):
        self.X = X
        self.y = y
        return self
    
    def predict(self, tests):
        predictions = []
        y_list = list(self.y)
        
        for test in tqdm(tests):
            train_line_index = 0
            distances_to_test = {}
            for train_val in self.X:
                distances_to_test[train_line_index]= self.list_distance(test,train_val)
                train_line_index+=1
            neighbors =  sorted(distances_to_test,key=distances_to_test.get)[:self.n_neighbors]
            
            vote = [y_list[index] for index in neighbors]
            most_occuring_target = max(list(set(vote)),key=vote.count)
            predictions.append(most_occuring_target)
        return predictions
    
    def evaluate(self,X_normalized, Y, n_neighbors =5 ,n_splits=10):

        scores=[]
        for split in tqdm(range(n_splits)):
            knn = KNN(n_neighbors=n_neighbors)
            fold_start = split*len(X_normalized)//n_splits
            fold_stop = len(X_normalized) \
                if split == n_splits-1 \
                else (split+1)*len(X_normalized)//n_splits
            fold = knn.fit(np.concatenate([X_normalized[:fold_start],X_normalized[fold_stop:]]),np.concatenate([Y[:fold_start],Y[fold_stop:]]))
            prediction = fold.predict(X_normalized[fold_start:fold_stop])
            scores.append(self.f1_score(prediction=prediction,test=Y[fold_start:fold_stop]))
        
            
        print(f"f1-score moyen {np.array(scores).mean()} +/- {np.array(scores).std()}")
        return scores
                
    def find_optimal_kvalue(self,X_normalized,Y,n_split,n_neighbors_range=range(1,100,2)):
        """Grid Search CV"""
        dict_of_k_scores = {}
        for n_neighbors in n_neighbors_range:
            scores = self.evaluate(X_normalized, Y , n_neighbors, n_splits=n_split)
            current_mean_score = np.array(scores).mean()
            dict_of_k_scores[n_neighbors] = current_mean_score
        optimal_n_neighbors = max(dict_of_k_scores, key=dict_of_k_scores.get)
        print(f"optimal n_neighbors value is {optimal_n_neighbors}")