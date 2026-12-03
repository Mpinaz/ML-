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
    # Accuracy
    plt.figure()
    plt.plot(metrics["Accuracy Train"], label = "Train")
    plt.plot(metrics["Accuracy Val"], label = "Validation")    
    plt.title("Accuracy")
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

def Calculate_Accuracy(CM):
    return (CM[0][0] + CM[1][1]) / (CM[0][0] + CM[0][1] + CM[1][0] + CM[1][1])

def Calculate_Precision(CM):
    True_Prec  = CM[0][0] / (CM[0][0] + CM[0][1])
    False_Prec = CM[1][1] / (CM[1][1] + CM[0][1])

    return (True_Prec + False_Prec) / 2

def Calculate_Recall(CM):
    True_Rec  = CM[0][0] / (CM[0][0] + CM[1][0])
    False_Rec = CM[1][1] / (CM[1][1] + CM[1][0])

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

def Confusion_Matrix(Pred, label):
    pred_pos = Pred.reshape(-1) >= 0.5
    y_pos = label.reshape(-1) == 1
    
    CM = [[np.sum( pred_pos &  y_pos),
           np.sum( pred_pos & ~y_pos)],
          [np.sum(~pred_pos &  y_pos),
           np.sum(~pred_pos & ~y_pos)]]
    return CM

def Loss(pred, label):
    pred = pred.reshape(-1)
    label = label.reshape(-1)
    return ((-1/len(pred)) * (label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8)))[0]

def Scaling(Data, Type_of_Data):
    tmp = np.array([])
    if Type_of_Data.lower() == "xor":
        tmp = Data[:,0] * Data[:,1]

    if Type_of_Data.lower() == "circles":
            tmp = Data[:,0]**2 + Data[:,1]**2
    
    return np.stack(Data, tmp)

def Training(model, Epochs, Reg_Weight, lr):
    
    Metrics = {
        "BCE Loss Train" : [],
        "Precision Train": [],
        "Recall Train": [],
        "BCE Train": [],
        "Accuracy Train" : [],
        
        "BCE Loss Val" : [],
        "Precision Val": [],
        "Recall Val": [],
        "BCE Val": [],
        "Accuracy Val" : [],
        "Regularization": []}
    
    for epoch in range(Epochs):

        # Training
        Train_Pred = model.forward(X_train.T)
        Train_Loss = Loss(Train_Pred, Y_train)
        model.Backward(X_train, Train_Pred, Y_train[:, None], lr, Reg_Weight)
        CM_Train = Confusion_Matrix(Train_Pred, Y_train)
        Train_Accuracy = Calculate_Accuracy(CM_Train)

        # Validation
        Val_Pred = model.forward(X_val.T)

        Val_Loss = Loss(Val_Pred, Y_val)
        CM_Val = Confusion_Matrix(Val_Pred, Y_val)
        Val_Accuracy = Calculate_Accuracy(CM_Val)
        
        Regularization = 0
        for W in model.weights:
            W_Sq = np.sum(W**2)
            Regularization += Reg_Weight * W_Sq
        
        if not ((epoch + 1) % (10)):
            Metrics["Precision Train"].append(Calculate_Precision(CM_Train))
            Metrics["Recall Train"].append(Calculate_Recall(CM_Train))
            Metrics["BCE Loss Train"].append(Train_Loss)
            Metrics["Accuracy Train"].append(Train_Accuracy)
            
            Metrics["Precision Val"].append(Calculate_Precision(CM_Val))
            Metrics["Recall Val"].append(Calculate_Recall(CM_Val))
            Metrics["BCE Loss Val"].append(Val_Loss)
            Metrics["Accuracy Val"].append(Val_Accuracy)
            
            Metrics["Regularization"].append(Regularization)

        if not ((epoch + 1) % (Epochs // 4)):
            print(f"Risultati Epoca {epoch + 1}:\nBCE Train: {Train_Loss:.2e} |Acc Train: {Train_Accuracy:.2f}\nBCE Val: {Val_Loss:.2e} |Acc Val: {Val_Accuracy:.2f}\n")
        
    return Metrics

def Evaluation(model, X, Y):
    Pred = model.forward(X.T)
    CM = Confusion_Matrix(Pred, Y)
    BCE = Loss(Pred, Y)
    Precision = Calculate_Precision(CM)
    Recall = Calculate_Recall(CM)
    Accuracy = Calculate_Accuracy(CM)

    return f"Accuracy: {Accuracy:.2f}\nPrecision: {Precision:.2f}\nRecall: {Recall:.2f}\nLoss: {BCE:.3f}"






Type_of_Dataset = "Xor" # Circles, Xor, Linear
X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset(Type_of_Dataset) 

std = np.std(X_train)
X_train = Preprocessing(X_train, std)

Epochs = 1000

# Neural Net
# Hidden_Layers = [2,16]
# Reg_Weight = [0, 1e-3]
# lr = 0.1
# Seeds = [0,1,2]
# Saves_NN = {}

# for h in Hidden_Layers:
#     for l in Reg_Weight:
#         for s in Seeds:
#             model = Nerual_Net([X_train[0].size, h, 1], s)
#             metrics = Training(model, Epochs, l, lr)
#             Saves_NN[f"h: {h},l: {l}, s: {s}"] = [model, metrics]


# for label, [m, h] in list(Saves_NN.items()):
#     print(Evaluation(m, X_test, Y_test),"\n")
#     plt.plot(h["Accuracy Val"], label = label)
# plt.legend()
# plt.show()
# Make_Plots(metrics)

# gx, gy = np.meshgrid(np.linspace(X_test[:,0].min()-1, X_test[:,0].max()+1, 150),
#                      np.linspace(X_test[:,1].min()-1, X_test[:,1].max()+1, 150))
# grid = np.c_[gx.ravel(), gy.ravel()]          # (22500, 2)

# P = model.forward(grid).reshape(gx.shape)     # (22500,) -> (150, 150)
# plt.figure()
# plt.contourf(gx, gy, P, levels=20, cmap="coolwarm", alpha=0.7)
# plt.contour(gx, gy, P, levels=[0.5], colors="k")   # decision boundary
# plt.scatter(X_test[:,0], X_test[:,1], c=Y_test.ravel(), cmap="coolwarm", edgecolor="k")
# plt.colorbar(label="P(y=1)")
# plt.show()






# Logistic Regression
# Reg_Weight = [0, 1e-2, 1e-3]
# lr = 0.05
# Saves_LR = {}
# for l in Reg_Weight:
#     model = Logistic_Reg(X_train[0].size)
#     metrics = Training(model, Epochs, l, lr)
    # Saves_LR[l] = [model, metrics]   
    # Make_Plots(metrics)

# z_data = X_test @ model.weights.reshape(-1) + model.bias).reshape(-1)[0]                                      
# zs = np.linspace(z_data.min() - 1, z_data.max() + 1, 300)

# def Sigmoid(z):
#     return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# y = np.asarray(Y_test).reshape(-1)
# plt.plot(zs, Sigmoid(zs), "k")
# plt.scatter(z_data, y, c=y, cmap="coolwarm", edgecolor="k")
# plt.legend()
# plt.show()




# Support Vector Machine
C_values = [0.1, 1, 10]
for c in C_values:
    model_svm = svm.SVC(kernel="linear", C = c)
    model_svm.fit(X_train, Y_train)
    print(model_svm.score(X_test, Y_test))

X = X_test
Y = Y_test
w = model_svm.coef_[0]
b = model_svm.intercept_[0]

x_min, x_max = X_test[:, 0].min() - 1, X_test[:, 0].max() + 1
y_min, y_max = X_test[:, 1].min() - 1, X_test[:, 1].max() + 1
x1 = np.linspace(x_min, x_max, 200)

boundary  = (-b     - w[0] * x1) / w[1]
margin_up = ( 1 - b - w[0] * x1) / w[1]
margin_dn = (-1 - b - w[0] * x1) / w[1]

plt.figure(figsize=(7, 5))
plt.scatter(X_test[:, 0], X_test[:, 1], cmap = "coolwarm",c=Y_test, alpha=0.7)
plt.plot(x1, boundary, "k-", label="decision boundary")
plt.plot(x1, margin_up, "k--", lw=1, label="margini")
plt.plot(x1, margin_dn, "k--", lw=1)

plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.legend()
plt.show()
