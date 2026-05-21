from data_loader import load_normalized_data
import pandas as pd
from knn import KNN

if __name__ == "__main__":
    X_normalized, Y, standard_scaler_object = load_normalized_data(file_path="bienetre.xlsx")
    knn = KNN(5)

    knn = knn.evaluate(X_normalized=X_normalized,Y=Y)
    #knn.find_optimal_kvalue(X_normalized,Y,10)
