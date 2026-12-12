import numpy as np
import matplotlib.pyplot as plt
import time
import pandas as pd

from Nerual_Net import Nerual_Net
from Logistic import Logistic_Reg
from sklearn import svm

# Functions for plots
def Plot_of_datasets():
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for i, Dataset in enumerate(["Linear", "Xor", "Circles"]):
        X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset(Dataset)
        x = np.vstack((X_train, X_val, X_test))
        y = np.hstack((Y_train, Y_val, Y_test))
        ax[i].scatter(x[:,0],x[:,1], c=y, s=10, cmap = "coolwarm")

        ax[i].set_title(Dataset)
        ax[i].set_aspect("equal")

    plt.tight_layout()
    plt.show()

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

def Plot_of_test(ax, model, X_test, Y_test, Type_of_Model, gx, gy, grid):

    if Type_of_Model == "SVM":
        P = model.predict(grid)
        D = model.decision_function(grid).reshape(gx.shape)
    
    else:
        P = model.forward(grid.T)

    P = P.reshape(gx.shape)
    
    ax.contourf(gx, gy, P, levels=[0, 0.5, 1], cmap="coolwarm", alpha=0.7)
    ax.contour(gx, gy, D if Type_of_Model == "SVM" else P, levels=[0.5], colors="k")
    ax.scatter(X_test[:,0], X_test[:,1], c=Y_test, cmap="coolwarm", edgecolor="k")
    
    pad = 0.2
    ax.set_xlim(X_test[:,0].min() - pad, X_test[:,0].max() + pad)
    ax.set_ylim(X_test[:,1].min() - pad, X_test[:,1].max() + pad)

  
# Functions for Best Parameters
def Hyperparameters_NN(Hidden_Layers, Lambdas, Seeds):
    lr = 0.05
    Saves_per_Config = {}
    Saves_NN = []
    for h in Hidden_Layers:
        for l in Lambdas:
            Err = 0
            Saves_per_Seed = {}
            for s in Seeds:
                model = Nerual_Net([X_train[0].size, h, 1], s)
                
                start = time.time()
                metrics = Training(model, Epochs, X_train, Y_train, X_val, Y_val, l, lr)
                delta = time.time() - start
                
                Err += Evaluation(model, X_val, Y_val)
                Saves_per_Seed[s] = [(h,l), model, metrics, delta]

            Saves_NN.append((Err / 3, h, l))
            Saves_per_Config[(h,l)] = Saves_per_Seed


    Err, h, l = sorted(Saves_NN, key=lambda x: (x[0], x[1], -x[2]))[0]
    return Saves_per_Config[(h,l)], Err

def Hyperparameters_LR(Lambdas):
    Saves_LR = []
    lr = 0.1
    for l in Lambdas:
        model = Logistic_Reg(X_train[0].size)
        start = time.time()
        metrics = Training(model, Epochs, X_train, Y_train, X_val, Y_val, l, lr)
        delta = time.time() - start
        Err = Evaluation(model, X_val, Y_val)
        Saves_LR.append((model, metrics, delta, Err, l))
    model, metrics, delta, Err, lam = sorted(Saves_LR, key = lambda x: (x[-2], -x[-1]))[0]
    
    return model, metrics, delta, Err, lam


# Metrics
def Loss(pred, label):
    pred = pred.reshape(-1)
    label = label.reshape(-1)
    return ((-1/len(pred)) * np.sum(label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8)))

def Evaluation(model, X, Y):
    
    Pred = model.forward(X.T)
    Err = np.mean((Pred.reshape(-1)  >= 0.5) != Y)
    return Err

# Handling Datasets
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
    
    # if (set(Y_train) == set(Y_val) == set(Y_test)):
    #     print(f"I set di Label sono valori {set(Y_test)}")
    # else: raise ValueError("Le label non sono Uguali per tutti gli insiemi di labels")

    # if not (np.isnan(X_train).any() or np.isnan(X_val).any() or np.isnan(X_test).any()):
    #     print("Non ci sono valori nulli negli input")
    # else: raise ValueError("Alcuni set di Input hanno valori Nulli")
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test

def Preprocessing(Train, Val, Test, gx, gy, gz, check):
    mu = np.mean(Train, axis=0)
    s = np.std(Train, axis=0, ddof = 0)
    s = np.where(s == 0, 1, s)

    Train = (Train - mu) / s
    Val = (Val - mu) / s
    Test = (Test - mu) / s
    gx = (gx - mu[0]) / s[0]
    gy = (gy - mu[1]) / s[1]
    if check:
        gz = (gz - mu[2]) / s[2]
    
    # print(f"Media e Deviazione Standard del dataset di Training dopo Normalizzazione: \n{np.mean(Train):.2e}\n{np.std(Train)}\n{np.mean(Val):.2e}\n{np.std(Val)}\n{np.mean(Test):.2e}\n{np.std(Test)}")
    
    return Train, Val, Test, gx, gy, gz
def Scaling(Data, Type_of_Data):
    tmp = np.array([])
    if Type_of_Data.lower() == "xor":
        tmp = Data[:,0] * Data[:,1]

    if Type_of_Data.lower() == "circles":
            tmp = Data[:,0]**2 + Data[:,1]**2
    tmp = tmp[:,None]

    return np.hstack((Data, tmp))

# Training and Evaluation of models
def Training(model, Epochs, X_train, Y_train, X_Val, Y_Val, Reg_Weight, lr):
    
    Metrics = {
        "BCE Loss Train" : [],
        "BCE Loss Val" : [],

        "Regularization": []}
    
    for epoch in range(Epochs):

        # Training
        Train_Pred = model.forward(X_train.T)
        Train_Loss = Loss(Train_Pred, Y_train)

        model.Backward(X_train, Train_Pred, Y_train[:, None], Reg_Weight)

        # Validation
        Val_Pred = model.forward(X_Val.T)

        Val_Loss = Loss(Val_Pred, Y_Val)

        
        Regularization = 0
        for W in model.weights:
            W_Sq = np.sum(W**2)
            Regularization += Reg_Weight * W_Sq

        model.Update(lr)
        
        if not (epoch % (10)) or epoch == Epochs-1:
            Metrics["BCE Loss Train"].append(Train_Loss)  
            Metrics["BCE Loss Val"].append(Val_Loss)

            Metrics["Regularization"].append(Train_Loss + Regularization)

        # if not ((epoch + 1) % (Epochs // 4)):
        #     print(f"Risultati Epoca {epoch + 1}:\nBCE Train: {Train_Loss:.2e} |Acc Train: {Train_Accuracy:.2f}\nBCE Val: {Val_Loss:.2e} |Acc Val: {Val_Accuracy:.2f}\n")
    return Metrics

Epochs = 1000
Datasets = ["Linear", "Xor", "Circles", "New Circles", "New Xor"] 
Type_of_Model = ["Neural Net", "Logistic Reg", "SVM"]
fig, ax = plt.subplots(len(Type_of_Model), len(Datasets), figsize = (3*len(Type_of_Model), 3*len(Datasets)))

for i, Type_of_Dataset in enumerate(Datasets):
    
    Adding_Feature = False

    if Type_of_Dataset in ["New Circles", "New Xor"]:
        Type_of_Dataset = Type_of_Dataset.split(" ")[-1].lower()
        Adding_Feature = True
        
    X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset(Type_of_Dataset) 

    gx, gy = np.meshgrid(np.linspace(X_test[:,0].min()-1, X_test[:,0].max()+1, 150),
                         np.linspace(X_test[:,1].min()-1, X_test[:,1].max()+1, 150)) 

    gz = 0
    if Adding_Feature:
        gz = np.array(gx**2 + gy**2) if Type_of_Dataset == "circles" else np.array(gx * gy)
        X_train = Scaling(X_train, Type_of_Dataset)
        X_val = Scaling(X_val, Type_of_Dataset)
        X_test = Scaling(X_test, Type_of_Dataset)

    X_train, X_val, X_test, gx, gy, gz= Preprocessing(X_train, X_val, X_test, gx, gy, gz, Adding_Feature)

    grid = np.c_[gx.ravel(), gy.ravel(), gz.ravel()] if Adding_Feature else np.c_[gx.ravel(), gy.ravel()]

    # Neural Net
    Hidden_Layers = [2,16]
    Reg_Weight = [0, 1e-3]
    Seeds = [0,1,2]
    Best_NN, Err_NN = Hyperparameters_NN(Hidden_Layers, Reg_Weight, Seeds) # Best_NN è Dict per seed con valori [(h,l), model, metrics, delta]

    # Logistic Regression
    Reg_Weight = [0, 1e-2, 1e-3]
    Model_LR, metrics, delta_LR, Err_LR, lam_LR = Hyperparameters_LR(Reg_Weight)


    # Support Vector Machine
    C_values = [0.1, 1, 10]
    SVM_Saves = []
    for c in C_values:
        model = svm.SVC(kernel="linear", C = c)
        start = time.time()
        model.fit(X_train, Y_train)
        delta = time.time() - start
        SVM_Saves.append((model, delta, 1 - model.score(X_val, Y_val), c))

    Model_SVM, delta_SVM, Err_SVM, C_SVM = sorted(SVM_Saves, key = lambda x: (x[-2], x[-1]))[0]

    
    ax[0][i].set_title(Type_of_Dataset)
    for j, m in enumerate([Best_NN[0][1], Model_LR, Model_SVM]):        
        ax[j][0].set_ylabel(Type_of_Model[j], fontsize=12)
        Plot_of_test(ax[j][i], m, X_test, Y_test, Type_of_Model[j], gx, gy, grid)


    (h, l) = Best_NN[0][0]
    Data_Table = {
        "Neural Network" : [(h,l)],
        "Logistic Regression" : [lam_LR], 
        "Support Vector Machine" : [C_SVM]}

    for X, Y in zip([X_train, X_val, X_test],[Y_train, Y_val, Y_test]):
        if Adding_Feature:
            Data_Table["Neural Network"].append(np.nan)
            Data_Table["Logistic Regression"].append(Evaluation(Model_LR, X, Y))
            Data_Table["Support Vector Machine"].append(np.nan)
        else:
            NN_Err = []
            for NN in Best_NN.values():
                model = NN[1]
                NN_Err.append(Evaluation(model, X, Y))
            NN_Err = np.array(NN_Err)
            Data_Table["Neural Network"].append(f"{np.mean(NN_Err):.2f} ± {np.std(NN_Err, ddof = 1):.2f}")
            Data_Table["Logistic Regression"].append(Evaluation(Model_LR, X, Y))
            Data_Table["Support Vector Machine"].append(1 - Model_SVM.score(X, Y))

    Test_Loss_NN = []
    for NN in Best_NN.values():
        model = NN[1]
        Test_Loss_NN.append(Loss(model.forward(X_test.T), Y_test))
    
    Values_NN = f"{np.mean(Test_Loss_NN):.2f} ± {np.std(Test_Loss_NN, ddof = 1):.2f}"
    


    if Adding_Feature:
        Data_Table["Neural Network"].append(np.nan)
        Data_Table["Logistic Regression"].append(Loss(Model_LR.forward(X_test.T), Y_test))
        Data_Table["Support Vector Machine"].append(np.nan)
        
        Data_Table["Neural Network"].append(np.nan)
        Data_Table["Logistic Regression"].append(delta_LR)
        Data_Table["Support Vector Machine"].append(np.nan)
    else:
        Data_Table["Neural Network"].append(Values_NN)
        Data_Table["Logistic Regression"].append(Loss(Model_LR.forward(X_test.T), Y_test))
        Data_Table["Support Vector Machine"].append(np.nan)
        
        Data_Table["Neural Network"].append(Best_NN[0][-1])
        Data_Table["Logistic Regression"].append(delta_LR)
        Data_Table["Support Vector Machine"].append(delta_SVM)


    col = ["Hyperparams", "Train err", "Val err", "Test err", "Test BCE", "Time"]
    Final = pd.DataFrame(Data_Table, index = col).T
    Type_of_Dataset = f"New {Type_of_Dataset}" if Adding_Feature else Type_of_Dataset
    print(Type_of_Dataset,"\n",Final)

plt.show()