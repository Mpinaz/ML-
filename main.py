import numpy as np
import matplotlib.pyplot as plt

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

def Plot_of_test(ax, model, X_test, Y_test, Type_of_Dataset, Type_of_Model):

    gx, gy = np.meshgrid(np.linspace(X_test[:,0].min()-1, X_test[:,0].max()+1, 150),
                         np.linspace(X_test[:,1].min()-1, X_test[:,1].max()+1, 150))

    if X_test.shape[1] == 2:
        grid = np.c_[gx.ravel(), gy.ravel()]
    
    else:        
        match Type_of_Dataset.lower():
            
            case "circles":
                gz = np.array(gx**2 + gy**2)
            
            case "xor":
                gz = np.array(gx * gy)
            
            case _: raise ValueError("Tipo di Dataset non riconosciuto")
        grid = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]

    D = None
    if Type_of_Model == "SVM":
        P = model.predict(grid)
        D = model.decision_function(grid).reshape(gx.shape)
    
    else:
        P = model.forward(grid.T)

    P = P.reshape(gx.shape)
    
    ax.contourf(gx, gy, P, levels=[0, 0.5, 1], cmap="coolwarm", alpha=0.7)
    ax.contour(gx, gy, D if model == "SVM" else P, levels=[0.5], colors="k")
    ax.scatter(X_test[:,0], X_test[:,1], c=Y_test, cmap="coolwarm", edgecolor="k")
    
    pad = 0.2
    ax.set_xlim(X_test[:,0].min() - pad, X_test[:,0].max() + pad)
    ax.set_ylim(X_test[:,1].min() - pad, X_test[:,1].max() + pad)

  
# Functions for Best Parameters
def Hyperparameters_NN(Hidden_Layers, Lambdas, Seeds):
    Saves_per_Seed = {}
    for s in Seeds:
        Saves_NN = []
        for h in Hidden_Layers:
            for l in Lambdas:
                model = Nerual_Net([X_train[0].size, h, 1], s)
                metrics = Training(model, Epochs, X_train, Y_train, X_val, Y_val, l, lr)
                _, Err = Evaluation(model, X_val, Y_val)
                Saves_NN.append([model, metrics, Err, h ,l])
        [model_NN, metrics, Err, h, l] = sorted(Saves_NN, key=lambda x: (-x[2], x[-2], x[-1]), reverse=True)[0]
        Saves_per_Seed[s] = [model_NN, metrics, Err, h, l]

    return Saves_per_Seed

def Hyperparameters_LR(Lambdas):
    Saves_LR = []
    for l in Lambdas:
        model = Logistic_Reg(X_train[0].size)
        metrics = Training(model, Epochs, X_train, Y_train, X_val, Y_val, l, lr)
        _, Err = Evaluation(model, X_val, Y_val)
        Saves_LR.append((model, metrics, Err, l))
    model, metrics, Err, lam = sorted(Saves_LR, key = lambda x: (-x[-2], x[-1]))[0]
    
    return model, metrics, Err, lam


# Metrics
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
    return ((-1/len(pred)) * np.sum(label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8)))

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

def Evaluation(model, X, Y):
    
    Pred = model.forward(X.T)
    Err = np.mean((Pred.reshape(-1)  >= 0.5) != Y)   

    BCE = Loss(Pred, Y)
    CM = Confusion_Matrix(Pred, Y)
    Precision = Calculate_Precision(CM)
    Recall = Calculate_Recall(CM)
    Accuracy = Calculate_Accuracy(CM)

    return f"Accuracy: {Accuracy:.2f}\nPrecision: {Precision:.2f}\nRecall: {Recall:.2f}\nLoss: {BCE:.2e}", Err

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

def Preprocessing(Data):
    mu = np.mean(Data)
    s = np.std(Data)

    Data = (Data - mu) / s
    
    # print(f"Media e Deviazione Standard del dataset di Training dopo Normalizzazione: \n{np.mean(Data):.2e}\n{np.std(Data)}")
    
    return Data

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
        model.Backward(X_train, Train_Pred, Y_train[:, None], Reg_Weight)

        # Validation
        Val_Pred = model.forward(X_Val.T)

        Val_Loss = Loss(Val_Pred, Y_Val)
        CM_Val = Confusion_Matrix(Val_Pred, Y_Val)
        Val_Accuracy = Calculate_Accuracy(CM_Val)
        
        Regularization = 0
        for W in model.weights:
            W_Sq = np.sum(W**2)
            Regularization += Reg_Weight * W_Sq

        model.Update(lr)
        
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

Epochs = 1000
Datasets = ["Linear", "Circles", "Xor", "New Circles", "New Xor"]
Type_of_Model = ["Neural Net", "Logistic Reg", "SVM"]
fig, ax = plt.subplots(len(Type_of_Model), len(Datasets), figsize = (3*len(Type_of_Model), 3*len(Datasets)))

for i, Type_of_Dataset in enumerate(Datasets):
    Adding_Feature = False
    
    if Type_of_Dataset in ["New Circles", "New Xor"]:
        Type_of_Dataset = Type_of_Dataset.split(" ")[-1]
        Adding_Feature = True
    
    X_train, Y_train, X_val, Y_val, X_test, Y_test = Select_Dataset(Type_of_Dataset) 
    
    X_train = Preprocessing(X_train)
    X_val = Preprocessing(X_val)
    X_test = Preprocessing(X_test)

    if Adding_Feature:
        X_train = Scaling(X_train, Type_of_Dataset)
        X_val = Scaling(X_val, Type_of_Dataset)
        X_test = Scaling(X_test, Type_of_Dataset)


    # Neural Net
    Hidden_Layers = [2,16]
    Reg_Weight = [0, 1e-3]
    lr = 0.1
    Seeds = [0,1,2]
    Best_NN = Hyperparameters_NN(Hidden_Layers, Reg_Weight, Seeds) # Dict [model_NN, metrics, Err, h, l]

    Err_NN = 0
    for NN_per_seed in list(Best_NN.values()):
        Err_NN += NN_per_seed[-3]
    Err_NN /= 3


    # Logistic Regression
    Reg_Weight = [0, 1e-2, 1e-3]
    lr = 0.05
    Model_LR, metrics, Err_LR, lam_LR = Hyperparameters_LR(Reg_Weight)


    # Support Vector Machine
    C_values = [0.1, 1, 10]
    SVM_Saves = []
    for c in C_values:
        model = svm.SVC(kernel="linear", C = c)
        model.fit(X_train, Y_train)
        SVM_Saves.append((model, model.score(X_val, Y_val), c))

    Model_SVM, Err_SVM, C_SVM = sorted(SVM_Saves, key = lambda x: (-x[-2], x[-1]))[0]


    print(f"Dataset {Type_of_Dataset}:\nErrore NN: {Err_NN:.2f}\nErrore LR: {Err_LR:.2f}\nErrore SVM: {(1 - Err_SVM):.2f}\n\n")

    
    ax[0][i].set_title(Type_of_Dataset)
    for j, m in enumerate([Best_NN[0][0], Model_LR, Model_SVM]):        
        ax[j][0].set_ylabel(Type_of_Model[j], fontsize=12)
        Plot_of_test(ax[j][i], m, X_test, Y_test, Type_of_Dataset, Type_of_Model[j])

plt.show()