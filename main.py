import numpy as np
import matplotlib.pyplot as plt

from Nerual_Net import Nerual_Net
from Logistic import Logistic_Reg
from sklearn import svm

def Make_Plots(metrics):   
    # Loss
    plt.figure()
    plt.plot(metrics["BCE Loss Train"], label = "Train")
    plt.plot(metrics["BCE Loss Val"], label = "Validation")    
    plt.title("Loss")
    plt.xlabel("epochs")
    plt.legend()
    
    # Regularizator
    plt.figure()
    plt.plot(metrics["Regularization"], label = "Reg")    
    plt.title("Regularizer")
    plt.xlabel("epochs")
    plt.legend()
    
    # Precision
    plt.figure()
    plt.plot(metrics["Precision Train"], label = "Train")
    plt.plot(metrics["Precision Val"], label = "Validation")    
    plt.title("Precision")
    plt.xlabel("epochs")
    plt.legend()

    # Recall
    plt.figure()
    plt.plot(metrics["Recall Train"], label = "Train")
    plt.plot(metrics["Recall Val"], label = "Validation")    
    plt.title("Recall")
    plt.xlabel("epochs")
    plt.legend()

    plt.show()

def Calculate_Precision(CM):
    True_Prec  = CM[0][0] / (CM[0][0] + CM[0][1])
    False_Prec = CM[1][1] / (CM[1][1] + CM[0][1])

    return (True_Prec + False_Prec) / 2

def Calculate_Recall(CM):
    True_Rec  = CM[0][0] / (CM[0][0] + CM[0][1])
    False_Rec = CM[1][1] / (CM[1][1] + CM[0][1])

    return (True_Rec + False_Rec) / 2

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

def Update_CM(CM, Pred, label):
    
    if (Pred >= 0.5 and label == 1):
        CM[0][0] += 1
    
    elif (Pred < 0.5 and label == 0):
        CM[1][1] += 1
    
    elif (Pred >= 0.5 and label == 0):
        CM[0][1] += 1
    
    else:
        CM[1][0] += 1
    return CM

def Loss(pred, label):
    return -1 * (label * np.log(pred + 1e-8) + (1 - label)*np.log(1 - pred + 1e-8))

def Scaling(Data, Type_of_Data):
    tmp = np.array([])
    if Type_of_Data.lower() == "xor":
        tmp = Data[:,0] * Data[:,1]

    if Type_of_Data.lower() == "xor":
            tmp = Data[:,0]**2 + Data[:,1]**2
    
    return np.stack(Data, tmp)

X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset("circles") # Circles, Xor, Linear

std = np.std(X_train)

X_train = Preprocessing(X_train, std)

def Training(model, Epochs, Reg_Weight, lr):
    
    Metrics = {
        "BCE Loss Train" : [],
        "Precision Train": [],
        "Recall Train": [],
        "BCE Train": [],
        
        "BCE Loss Val" : [],
        "Precision Val": [],
        "Recall Val": [],
        "BCE Val": [],
        "Regularization": []}
    
    for epoch in range(Epochs):
        BCE_loss_Train, BCE_loss_Val  = 0, 0

        # Training
        Conf_Mat = [[0, 0], [0, 0]]
        for x, y in zip(X_train, Y_train):
            Pred = model.forward(x)
            
            Conf_Mat = Update_CM(Conf_Mat, Pred, y)
            
            Train_Loss = Loss(Pred, y)
            BCE_loss_Train += Train_Loss
            model.Backward(x, Pred, y, lr)
        
        if not ((epoch + 1) % (10)):
            Metrics["Precision Train"].append(Calculate_Precision(Conf_Mat))
            Metrics["Recall Train"].append(Calculate_Recall(Conf_Mat))
        
        # Validation
        Conf_Mat = [[0, 0], [0, 0]]
        for x, y in zip(X_val, Y_val):
            
            Pred = model.forward(x)
            Conf_Mat = Update_CM(Conf_Mat, Pred, y)

            Val_Loss = Loss(Pred, y)
            BCE_loss_Val += Val_Loss
        
        Regularization = 0
        for W in model.weights:
            W = np.sum(W**2)
            Regularization += W
        Reg_Weight = Reg_Weight * Reg_Weight
        
        if not ((epoch + 1) % (10)):
            Metrics["Precision Val"].append(Calculate_Precision(Conf_Mat))
            Metrics["Recall Val"].append(Calculate_Recall(Conf_Mat))

            Metrics["BCE Loss Train"].append((BCE_loss_Train / len(X_train)) + Regularization)
            Metrics["BCE Loss Val"].append((BCE_loss_Val / len(X_val)) + Regularization)

            Metrics["Regularization"].append(Regularization)

        if not ((epoch + 1) % (Epochs // 4)):
            print(f"Risultati Epoca {epoch + 1}:\nBCE Train: {Metrics['BCE Loss Train'][-1][0]:.4f}\nBCE Val: {Metrics['BCE Loss Val'][-1][0]:.4f}\n")

        
    return Metrics


Epochs = 100
lr = 5e-4
Reg_Weight = 1e-3

# model = Nerual_Net([X_train[0].size, 10, 1], 39)
# metrics = Training(model, Epochs, Reg_Weight, lr)
# print(f"Model's precision: {metrics['Precision Val'][-1]:.2f}\nModel's Recall: {metrics['Recall Val'][-1]:.2f}")
# # Make_Plots(metrics)

# gx, gy = np.meshgrid(np.linspace(X_test[:,0].min()-1, X_test[:,0].max()+1, 150),
#                      np.linspace(X_test[:,1].min()-1, X_test[:,1].max()+1, 150))
# grid = np.c_[gx.ravel(), gy.ravel()]
# P = np.array([model.forward(pt).item() for pt in grid]).reshape(gx.shape)

# plt.contourf(gx, gy, P, levels=20, cmap="coolwarm", alpha=0.7)
# plt.contour(gx, gy, P, levels=[0.5], colors="k")   # decision boundary
# plt.scatter(X_test[:,0], X_test[:,1], c=Y_test, cmap="coolwarm", edgecolor="k")
# plt.colorbar(label="P(y=1)")
# plt.show()



# model = Logistic_Reg(X_train[0].size)
# metrics = Training(model, Epochs, Reg_Weight, lr)
# print(f"Model's precision: {metrics['Precision Val'][-1]}\nModel's Recall: {metrics['Recall Val'][-1]}")
# # Make_Plots(metrics)

# X = np.asarray(X_test)                    # shape (n, dim)
# z_data = X @ model.weights + model.bias   # logit di ogni campione

# zs = np.linspace(z_data.min() - 1, z_data.max() + 1, 300)
# def Sigmoid(x):
#     return 1 / (1 + np.exp(-x))

# plt.plot(zs, Sigmoid(zs), "k", label="sigmoide")
# plt.scatter(z_data, Y_test, c=Y_test, cmap="coolwarm", edgecolor="k", label="dati")
# plt.axhline(0.5, ls="--", c="gray")
# plt.xlabel("z = w·x + b"); plt.ylabel("P(y=1)")
# plt.legend(); plt.show()



# model_svm = svm.SVC(kernel="linear", C = 0.1)
# model_svm.fit(X_train, Y_train)
# print(model_svm.score(X_test, Y_test))