import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from Nerual_Net import Nerual_Net


def Select_Dataset(Choice):
    path = "data/"
    match Choice.lower():
        case "xor":
            path += "xor.npz"
        case "circles":
            path += "circles.npz"
        case "linear":
            path += "linear.npz"
        case _: 
            raise ValueError("La scelta è tra Circles - Linear - Xor")
    
    with np.load("data/xor.npz", allow_pickle=False) as data: 
        return data["X_train"], data["y_train"], data["X_val"], data["y_val"], data["X_test"], data["y_test"]
        
def Preprocessing(Data, s):
    mu = np.mean(Data)

    Data = (Data - mu) / s
    # print(np.mean(Data), np.std(Data))
    return Data

X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset("Xor")

std = np.std(X_train)
if std == 0: 
    print(f"Std è 0 quindi è stata impostata ad 1")
    std = 1

X_train = Preprocessing(X_train, std)
Y_train = Preprocessing(Y_train, std)
X_val = Preprocessing(X_val, std)
Y_val = Preprocessing(Y_val, std)
X_test = Preprocessing(X_test, std)
Y_test = Preprocessing(Y_test, std)

model = Nerual_Net([2,10,2])
