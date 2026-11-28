import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from Nerual_Net import Nerual_Net, Loss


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
    
    with np.load(path, allow_pickle=False) as data: 
        return data["X_train"], data["y_train"], data["X_val"], data["y_val"], data["X_test"], data["y_test"]
        
def Preprocessing(Data, s):
    mu = np.mean(Data)

    Data = (Data - mu) / s
    # print(np.mean(Data), np.std(Data))
    return Data

X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset("xor") # Circles, Xor, Linear

std = np.std(X_train)

X_train = Preprocessing(X_train, std)
X_val = Preprocessing(X_val, std)
X_test = Preprocessing(X_test, std)

def Training(model, Epochs, lr):
    Metrics = {
        "BCE Loss Train" : [],
        "BCE Loss Val" : []
    }
    for epoch in range(Epochs):
        BCE_loss_Train, BCE_loss_Val  = 0, 0
        for x, y in zip(X_train, Y_train):
            Pred = model.forward(x)
            Train_Loss = Loss(Pred, y)
            
            
            BCE_loss_Train += Train_Loss
            
            model.Backward(x, Pred, y, lr)

        for x, y in zip(X_val, Y_val):
            Pred = model.forward(x)
            Val_Loss = Loss(Pred, y)
            
            BCE_loss_Val += Val_Loss

        Metrics["BCE Loss Train"].append(BCE_loss_Train / len(X_train))
        Metrics["BCE Loss Val"].append(BCE_loss_Val / len(X_val))
        
        if not ((epoch + 1) % (Epochs // 4)):
            print(f"Risultati Epoca {epoch + 1}:\nBCE Train: {Metrics['BCE Loss Train'][-1]}\nBCE Val: {Metrics['BCE Loss Val'][-1]}\n")
    
    return Metrics


Epochs = 50
lr = 1e-3
model = Nerual_Net([2,10,1])
metrics = Training(model, Epochs, lr)

for label, elements in metrics.items():
    plt.plot(elements, label = label)

plt.legend()
plt.show()