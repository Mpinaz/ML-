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

def Plot_of_test(model, X_test, Y_test, Type_of_Dataset = ""):
    if X_test.shape[1] == 2:
        gx, gy = np.meshgrid(np.linspace(X_test[:,0].min()-1, X_test[:,0].max()+1, 150),
                            np.linspace(X_test[:,1].min()-1, X_test[:,1].max()+1, 150))
        grid = np.c_[gx.ravel(), gy.ravel()].T
    else:
        gx, gy = np.meshgrid(np.linspace(X_test[:,0].min()-1, X_test[:,0].max()+1, 150),
                            np.linspace(X_test[:,1].min()-1, X_test[:,1].max()+1, 150))
        match Type_of_Dataset.lower():
            case "circles":
                gz = np.array(gx**2 + gy**2)
            case "xor":
                gz = np.array(gx * gy)
            case _: raise ValueError("Tipo di Dataset non riconosciuto")

        grid = np.c_[gx.ravel(), gy.ravel(), gz.ravel()].T

    P = model.forward(grid).reshape(gx.shape)
    plt.figure()
    plt.contourf(gx, gy, P, levels=[0, 0.5, 1], cmap="coolwarm", alpha=0.7)
    plt.contour(gx, gy, P, levels=[0.5], colors="k")
    plt.scatter(X_test[:,0], X_test[:,1], c=Y_test, cmap="coolwarm", edgecolor="k")
    pad = 0.2
    plt.xlim(X_test[:,0].min() - pad, X_test[:,0].max() + pad)
    plt.ylim(X_test[:,1].min() - pad, X_test[:,1].max() + pad)
    plt.show()

def Calculate_Accuracy(CM):
    return (CM[0][0] + CM[1][1]) / (CM[0][0] + CM[0][1] + CM[1][0] + CM[1][1])

def Calculate_Precision(CM):
    True_Prec  = CM[0][0] / (CM[0][0] + CM[0][1])
    False_Prec = CM[1][1] / (CM[1][1] + CM[0][1])

    return (True_Prec + False_Prec) / 2

def Calculate_Recall(CM):
    True_Rec  = CM[0][0] / (CM[0][0] + CM[1][0])
    False_Rec = CM[1][1] / (CM[1][1] + CM[1][0] + 1e-8)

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
        X_train = data["X_train"]
        Y_train = data["y_train"]
        X_val = data["X_val"]
        Y_val = data["y_val"]
        X_test = data["X_test"]
        Y_test = data["y_test"]
    
    if (set(Y_train) == set(Y_val) == set(Y_test)):
        print(f"I set di Label sono valori {set(Y_test)}")
    else: raise ValueError("Le label non sono Uguali per tutti gli insiemi di labels")

    if not (np.isnan(X_train).any() or np.isnan(X_val).any() or np.isnan(X_test).any()):
        print("Non ci sono valori nulli negli input")
    else: raise ValueError("Alcuni set di Input hanno valori Nulli")
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test

def Preprocessing(Data, s):
    mu = np.mean(Data)
    Data = (Data - mu) / s
    print(f"Media e Deviazione Standard del dataset di Training dopo Normalizzazione: \n{np.mean(Data):.2e}\n{np.std(Data)}")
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
    tmp = tmp[:,None]

    return np.hstack((Data, tmp))

def Training(model, Epochs, X_train, Y_train, X_Val, Y_Val, Reg_Weight, lr):
    
    Metrics = {
        "BCE Loss Train" : [],
        "Precision Train": [],
        "Recall Train": [],
        "Accuracy Train" : [],
        
        "BCE Loss Val" : [],
        "Precision Val": [],
        "Recall Val": [],
        "Accuracy Val" : [],
        "Regularization": []}
    
    for epoch in range(Epochs):

        # Training
        Train_Pred = model.forward(X_train.T)
        Train_Loss = Loss(Train_Pred, Y_train)
        CM_Train = Confusion_Matrix(Train_Pred, Y_train)
        Train_Accuracy = Calculate_Accuracy(CM_Train)

        # Validation
        Val_Pred = model.forward(X_Val.T)

        Val_Loss = Loss(Val_Pred, Y_Val)
        CM_Val = Confusion_Matrix(Val_Pred, Y_Val)
        Val_Accuracy = Calculate_Accuracy(CM_Val)
        
        model.Backward(X_train, Train_Pred, Y_train[:, None], lr, Reg_Weight)
        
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

        # if not ((epoch + 1) % (Epochs // 4)):
        #     print(f"Risultati Epoca {epoch + 1}:\nBCE Train: {Train_Loss:.2e} |Acc Train: {Train_Accuracy:.2f}\nBCE Val: {Val_Loss:.2e} |Acc Val: {Val_Accuracy:.2f}\n")
    return Metrics

def Evaluation(model, X, Y):
    Pred = model.forward(X.T)
    CM = Confusion_Matrix(Pred, Y)
    BCE = Loss(Pred, Y)
    Precision = Calculate_Precision(CM)
    Recall = Calculate_Recall(CM)
    Accuracy = Calculate_Accuracy(CM)

    return f"Accuracy: {Accuracy:.2f}\nPrecision: {Precision:.2f}\nRecall: {Recall:.2f}\nLoss: {BCE:.2e}", Accuracy


Type_of_Dataset = "Circles" # Circles, Xor, Linear
X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset(Type_of_Dataset) 

std = np.std(X_train)
X_train = Preprocessing(X_train, std)

Epochs = 1000

# Neural Net
# Hidden_Layers = [2,16]
# Reg_Weight = [0, 1e-3]
# lr = 0.1
# Seeds = [0,1,2]
# Saves_NN, Hyperpar_NN= [], []
# i = 0

# for h in Hidden_Layers:
#     for l in Reg_Weight:
#         for s in Seeds:
#             model = Nerual_Net([X_train[0].size, h, 1], s)
#             metrics = Training(model, Epochs, X_train, Y_train, X_val, Y_val, l, lr)
#             _, Acc = Evaluation(model, X_test, Y_test)
#             Saves_NN.append([model, metrics, Acc, i])
#             Hyperpar_NN.append((h,l,s))
#             i += 1

# model_NN, metrics, Acc, idx = sorted(Saves_NN, key=lambda x: x[-1], reverse=True)[0]
# Results, _ = Evaluation(model_NN, X_test, Y_test)
# Final_NN_HP = Hyperpar_NN[idx]
# h,l,s = Final_NN_HP
# print(f"Hidden Layers: {h}\nLambda: {l}\nSeed: {s}\n",Results)
# Make_Plots(metrics)
# Plot_of_test(model_NN, X_test, Y_test)



# Logistic Regression
Reg_Weight = [0, 1e-2, 1e-3]
lr = 0.05
Saves_LR = []
for i, l in enumerate(Reg_Weight):
    model = Logistic_Reg(X_train[0].size)
    metrics = Training(model, Epochs, X_train, Y_train, X_val, Y_val, l, lr)
    _, Acc = Evaluation(model, X_test, Y_test)
    Saves_LR.append((model, metrics, Acc, i))


model_LR, metrics, Acc, idx = sorted(Saves_LR, key=lambda x: x[-1], reverse=True)[0]
Results, _ = Evaluation(model_LR, X_test, Y_test)
Best_C = Reg_Weight[idx]
print(f"Regularization Weight: {Best_C}\n",Results)
# Make_Plots(metrics)
Plot_of_test(model_LR, X_test, Y_test)




# Support Vector Machine
# C_values = [0.1, 1, 10]
# SVM_Saves = []
# for i, c in enumerate(C_values):
#     model = svm.SVC(kernel="linear", C = c)
#     model.fit(X_train, Y_train)
#     SVM_Saves.append((model, model.score(X_test, Y_test), i))

# model_SVM, Acc, idx = sorted(SVM_Saves, key=lambda x: x[1], reverse=True)[0]
# Best_C_svm = C_values[idx]
# w = model_SVM.coef_[0]
# b = model_SVM.intercept_[0]

# x_min, x_max = X_test[:, 0].min() - 1, X_test[:, 0].max() + 1
# y_min, y_max = X_test[:, 1].min() - 1, X_test[:, 1].max() + 1
# x1 = np.linspace(x_min, x_max, 200)

# boundary  = (-b - w[0] * x1) / w[1]

# plt.figure()
# plt.scatter(X_test[:,0], X_test[:,1], c=Y_test, cmap="coolwarm", edgecolor="k")
# plt.plot(x1, boundary, "k-")
# plt.show()

X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset(Type_of_Dataset)

X_train = Scaling(X_train, Type_of_Dataset)
std = np.std(X_train)
X_train = Preprocessing(X_train, std)

X_val = Scaling(X_val, Type_of_Dataset)

X_test = Scaling(X_test, Type_of_Dataset)


# h,l,s = Final_NN_HP
# model_NN = Nerual_Net([X_train[0].size, h, 1], s)
# metrics = Training(model_NN, Epochs, X_train, Y_train, X_val, Y_val, l, lr)
# Plot_of_test(model_NN, X_test, Y_test)

l = Best_C
for l in Reg_Weight:
    model_LR = Logistic_Reg(X_train[0].size)
    metrics = Training(model_LR, Epochs, X_train, Y_train, X_val, Y_val, l, lr = 0.1)
    # Make_Plots(metrics)
    Plot_of_test(model_LR, X_test, Y_test, Type_of_Dataset)

# model_SVC = svm.SVC(kernel="linear", C = Best_C_svm)
# model_SVC.fit(X_train, Y_train)

# w = model_SVC.coef_[0]
# b = model_SVC.intercept_[0]

# x_min, x_max = X_test[:, 0].min() - 1, X_test[:, 0].max() + 1
# y_min, y_max = X_test[:, 1].min() - 1, X_test[:, 1].max() + 1
# x1 = np.linspace(x_min, x_max, 200)

# boundary  = (-b - w[0] * x1) / w[1]

# plt.figure()
# plt.scatter(X_test[:,0], X_test[:,1], c=Y_test, cmap="coolwarm", edgecolor="k")
# plt.plot(x1, boundary, "k-")
# plt.show()