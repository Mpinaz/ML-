import numpy as np
import matplotlib.pyplot as plt
import time
import json

from Nerual_Net import Nerual_Net
from Logistic import Logistic_Reg
from sklearn import svm



def Cleaning(x):
    if isinstance(x, dict):
        return {(",".join(map(str, k)) if isinstance(k, tuple) else str(k)): Cleaning(v)
                for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [Cleaning(v) for v in x]
    if isinstance(x, np.ndarray):
        return Cleaning(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x

# Functions for plots
def Make_Plots(All_models, Dataset_Name):
    
    for hp, m in All_models["Logistic Regression"].items():
        if m["Chosen"]:
            LR = m
            HP_L = hp
    
    for hp, m in All_models["Neural Network"].items():
            if m["Chosen"]:
                [h, l, _] = hp
    
    fig1, ax1 = plt.subplots(2, 2, figsize=(10, 7))
    
    ax1[0][0].set_title(f"Logistic Regression {HP_L}")
    ax1[0][1].set_title(f"Neural Network")

    Metrics_LR = LR["metrics"]
    x = np.arange(0, 1001, 10)

    ax1[0][0].plot(x, Metrics_LR["Error Train"], color = "blue", label = "Train")
    ax1[0][0].plot(x, Metrics_LR["Error Val"], color = "Orange", label = "Val")
    ax1[0][0].set_ylabel("Error")
    ax1[0][0].legend()

    ax1[1][0].plot(x, Metrics_LR["BCE Regularized"], color = "blue", label = "Train + Reg")
    ax1[1][0].plot(x, Metrics_LR["BCE Loss Val"], color = "Orange", label = "Val")
    ax1[1][0].set_ylabel("Cross Entropy")
    ax1[1][0].legend()

    for hp, m in All_models["Neural Network"].items():
        if hp[0] == h and hp[1] == l:
            Metrics_NN = m["metrics"]
            
            ax1[0][1].plot(x, Metrics_NN["Error Train"], label = f"Train Seed {hp[-1]}")
            ax1[0][1].plot(x, Metrics_NN["Error Val"], label = f"Val Seed {hp[-1]}")
            ax1[0][1].set_ylabel("Error")
            ax1[0][1].legend()

            ax1[1][1].plot(x, Metrics_NN["BCE Regularized"], label = f"Train + Reg Seed {hp[-1]}")
            ax1[1][1].plot(x, Metrics_NN["BCE Loss Val"], label = f"Val Seed {hp[-1]}")
            ax1[1][0].set_ylabel("Cross Entropy")
            ax1[1][1].legend()
    fig1.suptitle(f"Metrics on {Dataset_Name} Dataset", fontsize=14)
    fig1.tight_layout()
    return fig1

def Plot_of_test(ax, model, X, Y, Type_of_Model, gx, gy, grid):
    if model is None:
        return
       
    if Type_of_Model == "SVM":
        D = model.decision_function(grid).reshape(gx.shape)
        m = max(np.max(np.abs(D)), 1e-6)
        ax.contourf(gx, gy, D, levels=[-m, 0, m], cmap="coolwarm", alpha=0.7)
        ax.contour(gx, gy, D, levels=[0], colors="k")
    
    else:
        P = model.forward(grid.T)
        P = P.reshape(gx.shape)
        
        ax.contourf(gx, gy, D if Type_of_Model == "SVM" else P, levels=[0, 0.5, 1], cmap="coolwarm", alpha=0.7)
        ax.contour(gx, gy, D if Type_of_Model == "SVM" else P, levels=[0.5], colors="k")
    
    ax.scatter(X[:,0], X[:,1], s=10, c=Y, cmap="coolwarm", edgecolor="k",linewidths=0.3, alpha = 0.6)
    pad = 0.2
    ax.set_xlim(X[:,0].min() - pad, X[:,0].max() + pad)
    ax.set_ylim(X[:,1].min() - pad, X[:,1].max() + pad)

def Formatting_for_Json(model, metrics, delta, Hyperpar, mu, s):
        
        if isinstance(Hyperpar, tuple):
            HP = {
                "Hidden Layer" : Hyperpar[0],
                "Lambda" : Hyperpar[1],
                "Seed" : Hyperpar[2]}
        else:
            HP ={"Lambda" : Hyperpar,}
        
        M = {
            "Weights" : model.weights,
            "Biases" : model.bias,
            "Hyperparameters" : HP,
            "mu": mu,
            "std": s}
        
        return {
            "model": M,
            "metrics": metrics,
            "time": delta,
            "Final Training Error": metrics["Error Train"][-1],
            "Final Validation Error":   metrics["Error Val"][-1],
            "Final Training BCE": metrics["BCE Loss Train"][-1],
            "Final Validation BCE":   metrics["BCE Loss Val"][-1],
            "Chosen" : False}

# Functions for Best Parameters
def Hyperparameters_NN(Hidden_Layers, Lambdas, Seeds, X_train, Y_train, X_val, Y_val, mu, std):
    lr = 0.05
    Epochs = 1000
    
    Saves_per_Config = {}
    Saves_NN = []
    Json_Report = {}
    
    for h in Hidden_Layers:
        for l in Lambdas:
            Err = 0
            Saves_per_Seed = {}
            for s in Seeds:
                model = Nerual_Net([X_train[0].size, h, 1], s)
                start = time.time()
                metrics = Training(model, Epochs, X_train, Y_train, X_val, Y_val, l, lr)
                delta = time.time() - start

                Err += Evaluation(model.forward(X_val.T), Y_val)
                
                Saves_per_Seed[s] = [(h,l), model, metrics, delta]
                Json_Report[(h,l,s)] = Formatting_for_Json(model, metrics, delta, (h,l,s), mu, std)
            
            Saves_NN.append((Err / 3, h, l))
            Saves_per_Config[(h,l)] = Saves_per_Seed


    Err, h, l = sorted(Saves_NN, key=lambda x: (x[0], x[1], -x[2]))[0]
    Json_Report[(h,l,0)]["Chosen"] = True
    Json_Report[(h,l,1)]["Chosen"] = True
    Json_Report[(h,l,2)]["Chosen"] = True
    return Saves_per_Config[(h,l)], Err, Json_Report

def Hyperparameters_LR(Lambdas, X_train, Y_train, X_val, Y_val, mu, s):
    Saves_LR = []
    lr = 0.1
    Json_Report = {}
    for l in Lambdas:
        model = Logistic_Reg(X_train[0].size)
        start = time.time()
        metrics = Training(model, 1000, X_train, Y_train, X_val, Y_val, l, lr)
        delta = time.time() - start
        Err = Evaluation(model.forward(X_val.T), Y_val)
        Json_Report[l] = Formatting_for_Json(model, metrics, delta, l, mu, s)
        Saves_LR.append((model, metrics, delta, Err, l))
    model, metrics, delta, Err, lam = sorted(Saves_LR, key = lambda x: (x[-2], -x[-1]))[0]
    
    Json_Report[lam]["Chosen"] = True
    
    return model, metrics, delta, Err, lam, Json_Report


# Metrics
def Loss(pred, label):
    pred = pred.reshape(-1)
    label = label.reshape(-1)
    return ((-1/len(pred)) * np.sum(label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8)))

def Evaluation(Pred, Y):
    Err = np.mean((Pred.reshape(-1) >= 0.5) != Y)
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

    # CHecks
    checks = {}
    
    Set = ["Train", "Validation", "Test"]
    for i, (X, Y) in enumerate(zip([X_train, X_val, X_test], [Y_train, Y_val, Y_test])):
        table_for_set = {
                "Bool Check" : True,
                "Input Shape": X.shape,
                "Labels Shape": Y.shape,
                "Finite Input" : bool(np.isfinite(X).all()),
                "Finite Labels" : bool(np.isfinite(Y).all()),
                "Unique Labels" : (np.unique(Y).tolist())}
        
        if (X.shape[0] != Y.shape[0]) or (set(Y) != {0, 1}) or (not table_for_set["Finite Input"]) or (not table_for_set["Finite Labels"]):
            table_for_set["Bool Check"] = False
        checks[Set[i]] = table_for_set
    
    for s, val in checks.items():
        if not val["Bool Check"]:
            raise ValueError(f"Check falliti sul set {s}")
    
    return X_train, Y_train, X_val, Y_val, X_test, Y_test, checks

def Preprocessing(Train, Val, Test, gx, gy, gz, Type_of_Dataset):
    mu = np.mean(Train, axis=0)
    s = np.std(Train, axis=0, ddof = 0)
    s = np.where(s == 0, 1, s)

    Train = (Train - mu) / s
    Val = (Val - mu) / s
    Test = (Test - mu) / s
    gx = (gx - mu[0]) / s[0]
    gy = (gy - mu[1]) / s[1]
    if mu.shape[0] > 2:
        gz = (gz - mu[2]) / s[2]

    # Checks
    mu_check = np.mean(Train, axis=0)
    std_check = np.std(Train, axis=0, ddof = 0)
    eps = 1e-5
    check = {
        "Bool Check" : True,
        "Mean before Norm" : mu,
        "Mean after Norm" : mu_check,
        "Std before Norm" : s,
        "Std after Norm" : std_check}
    
    if not (np.all(np.abs(mu_check) < eps) and np.all(np.abs(1 - std_check) < eps)):
        raise ValueError(f"Errore nella normalizzazione del Set di Training:\nMedia: {mu_check}\nDeviazione Standard: {std_check}")

    return Train, Val, Test, gx, gy, gz, mu, s, check

def Scaling(Data, Type_of_Data):
    tmp = np.array([])
    if Type_of_Data.lower() == "xor":
        tmp = Data[:,0] * Data[:,1]

    if Type_of_Data.lower() == "circles":
            tmp = Data[:,0]**2 + Data[:,1]**2
    tmp = tmp[:,None]

    return np.hstack((Data, tmp))

def Calculate_Metrics(model, Metrics, Train_Pred, Y_train, Val_Pred, Y_Val, lam):
    
    Train_Loss = Loss(Train_Pred, Y_train)
    Err_Train = Evaluation(Train_Pred, Y_train)

    Err_Val = Evaluation(Val_Pred, Y_Val)
    Val_Loss = Loss(Val_Pred, Y_Val)

    Regularization = 0
    for W in model.weights:
        W_Sq = np.sum(W**2)
        Regularization += lam * W_Sq

    Metrics["BCE Loss Train"].append(Train_Loss)
    Metrics["Error Train"].append(Err_Train) 
    
    Metrics["BCE Loss Val"].append(Val_Loss)
    Metrics["Error Val"].append(Err_Val)

    Metrics["BCE Regularized"].append(Train_Loss + Regularization)
    
    return Metrics


# Training Loop
def Training(model, Epochs, X_train, Y_train, X_Val, Y_Val, Reg_Weight, lr):
    
    Metrics = {
        "BCE Loss Train" : [],
        "Error Train": [],
        
        "BCE Loss Val" : [],
        "Error Val": [],

        "BCE Regularized": []}
    Train_Pred = model.forward(X_train.T)
    Val_Pred = model.forward(X_Val.T)

    Metrics = Calculate_Metrics(model, Metrics, Train_Pred, Y_train, Val_Pred, Y_Val, Reg_Weight)
    
    for epoch in range(Epochs):

        # Training
        Train_Pred = model.forward(X_train.T)

        model.Backward(X_train, Train_Pred, Y_train[:, None], Reg_Weight)
        model.Update(lr)
        
        if not ((epoch + 1) % 10):
            # Training Post Update
            Train_Pred = model.forward(X_train.T)
            
            # Validation
            Val_Pred = model.forward(X_Val.T)
            
            Metrics = Calculate_Metrics(model, Metrics, Train_Pred, Y_train, Val_Pred, Y_Val, Reg_Weight)

    return Metrics

Epochs = 1000
Datasets = ["Linear", "Xor", "Circles"] 
Type_of_Model = ["Neural Net (Seed 0)", "Logistic Reg", "SVM", "Logistic Reg Mapped Features"]
fig, ax = plt.subplots(len(Datasets), len(Type_of_Model), figsize = (3*len(Datasets), 3*len(Type_of_Model)))
Final_Table = {}

for i, Type_of_Dataset in enumerate(Datasets):

    Run = {}
    X_train, Y_train, X_val, Y_val, X_test, Y_test, Check_on_Data = Select_Dataset(Type_of_Dataset) 
    X_train_MF, X_val_MF, X_test_MF = None, None, None

    gx, gy = np.meshgrid(np.linspace(X_test[:,0].min()-1, X_test[:,0].max()+1, 150),
                         np.linspace(X_test[:,1].min()-1, X_test[:,1].max()+1, 150))

    X_train, X_val, X_test, gx, gy, _, mu, s, check_Norm = Preprocessing(X_train, X_val, X_test, gx, gy, np.array([]), Type_of_Dataset)
    grid = np.c_[gx.ravel(), gy.ravel()]

    Run["Checks"] = {
        "on Data" : Check_on_Data,
        "on Normlization" : check_Norm}
    
    # Neural Net
    Hidden_Layers = [2, 16]
    Reg_Weight = [0, 1e-3]
    Seeds = [0,1,2]
    Best_NN, Err_NN, NN_Json = Hyperparameters_NN(Hidden_Layers, Reg_Weight, Seeds, X_train, Y_train, X_val, Y_val, mu, s)

    # Logistic Regression
    Reg_Weight = [0, 1e-2, 1e-3]
    Model_LR, metrics_LR, delta_LR, Err_LR, lam_LR, LR_Json = Hyperparameters_LR(Reg_Weight, X_train, Y_train, X_val, Y_val, mu, s)

    # Support Vector Machine
    C_values = [0.1, 1, 10]
    SVM_Saves = []
    SVM_Json = {}
    for c in C_values:
        model = svm.SVC(kernel="linear", C = c)
        start = time.time()
        model.fit(X_train, Y_train)
        delta = time.time() - start
        err = 1 - model.score(X_val, Y_val)
        SVM_Saves.append((model, delta, err, c))

        # For Json Save
        M = {
            "Coefficient" : model.coef_,
            "Intercept" : model.intercept_,
            "C Value" : c,
            "Mean" : mu,
            "Std" : s}
        
        Single_SVM = {
            "model": M,
            "time": delta,
            "Final Training Error": 1 - model.score(X_train, Y_train),
            "Final Validation Error": err,
            "Chosen" : False}
        
        SVM_Json[c] = Single_SVM

    Model_SVM, delta_SVM, Err_SVM, C_SVM = sorted(SVM_Saves, key = lambda x: (x[-2], x[-1]))[0]
    SVM_Json[C_SVM]["Chosen"] = True

    # Logistic Regression with mapped features

    # Variables Used later and never initialized if Dataset is Linear
    Model_LRMF, metrics_LRMF, delta_LRMF, Err_LRMF, lam_LRMF, LRMF_Json = None, None, None, None, None, None
    if Type_of_Dataset != "Linear":
        
        
        X_train_MF, Y_train, X_val_MF, Y_val, X_test_MF, Y_test, _ = Select_Dataset(Type_of_Dataset)
        
        X_train_MF = Scaling(X_train, Type_of_Dataset)
        X_val_MF = Scaling(X_val, Type_of_Dataset)
        X_test_MF = Scaling(X_test, Type_of_Dataset)

        gx_MF, gy_MF = np.meshgrid(np.linspace(X_test_MF[:,0].min()-1, X_test_MF[:,0].max()+1, 150),
                                         np.linspace(X_test_MF[:,1].min()-1, X_test_MF[:,1].max()+1, 150))
        gz = np.array(gx**2 + gy**2) if Type_of_Dataset == "Circles" else np.array(gx * gy)

        X_train_MF, X_val_MF, X_test_MF, gx_MF, gy_MF, gz, mu_MF, S_MF, Check_on_Data_MF = Preprocessing(X_train_MF, X_val_MF, X_test_MF, gx_MF, gy_MF, gz, Type_of_Dataset)
        Run["Checks"]["Mapped set"] = Check_on_Data_MF
        
        grid_MF = np.c_[gx_MF.ravel(), gy_MF.ravel(), gz.ravel()]
        
        Reg_Weight = [0, 1e-2, 1e-3]
        Model_LRMF, metrics_LRMF, delta_LRMF, Err_LRMF, lam_LRMF, LRMF_Json = Hyperparameters_LR(Reg_Weight, X_train_MF, Y_train, X_val_MF, Y_val, mu_MF, S_MF) 
        


    
    models_ordered = [Best_NN[0][1], Model_LR, Model_SVM, Model_LRMF]
    ax[i][0].set_ylabel(Type_of_Dataset)
    for j, name in enumerate(Type_of_Model):
        ax[0][j].set_title(name)
        grid_x = gx
        grid_y = gy

        if Type_of_Dataset != "Linear" and name == "Logistic Reg Mapped Features":
            if name == "Logistic Reg Mapped Features":
                grid_x = gx_MF
                grid_y = gy_MF
                grid = grid_MF
            Plot_of_test(ax[i][j], models_ordered[j], X_train, Y_train, name, grid_x, grid_y, grid)
            
        elif name != "Logistic Reg Mapped Features":
            Plot_of_test(ax[i][j], models_ordered[j], X_train, Y_train, name, grid_x, grid_y, grid)

    
    (h, l) = Best_NN[0][0]
    Data_Table = {
        "Neural Network" : {"HyperParameters" : {"Layers" : h, "Lambda" : l}},
        "Logistic Regression" : {"HyperParameters" : {"lambda": lam_LR}}, 
        "Support Vector Machine" : {"HyperParameters" : {"C Value": C_SVM}},
        "Logistic Regression with Mapped Feature" : {"HyperParameters" : {"lambda": lam_LRMF}}}
    
    Set = ["Train", "Validation", "Test"]
    X_MF = [X_train_MF, X_val_MF, X_test_MF]
    for i, (X, Y) in enumerate(zip([X_train, X_val, X_test],[Y_train, Y_val, Y_test])):

        # Error for Dataset
        NN_Err = []
        for NN in Best_NN.values():
            model = NN[1]
            NN_Err.append(Evaluation(model.forward(X.T), Y))
        NN_Err = np.array(NN_Err)
        Data_Table["Neural Network"][f"Error on {Set[i]} Set"] = {"Mean" : np.mean(NN_Err), "Std" : np.std(NN_Err, ddof = 1)}
        Data_Table["Logistic Regression"][f"Error on {Set[i]} Set"] = Evaluation(Model_LR.forward(X.T), Y)
        Data_Table["Support Vector Machine"][f"Error on {Set[i]} Set"] = 1 - Model_SVM.score(X, Y)
        
        if Type_of_Dataset != "Linear":
            Data_Table["Logistic Regression with Mapped Feature"][f"Error on {Set[i]} Set"] = Evaluation(Model_LRMF.forward(X_MF[i].T), Y)


    Test_Loss_NN, Times= [], []
    for NN in Best_NN.values():
        model = NN[1]
        Test_Loss_NN.append(Loss(model.forward(X_test.T), Y_test))
        Times.append(NN[-1])
    

    Data_Table["Neural Network"][f"BCE on Test Set"] = {"Mean" : np.mean(Test_Loss_NN), "Std" : np.std(Test_Loss_NN, ddof = 1)}
    Data_Table["Logistic Regression"][f"BCE on Test Set"] = Loss(Model_LR.forward(X_test.T), Y_test)

    # Time
    Data_Table["Neural Network"]["Time"] = {"Mean" : np.mean(Times), "Std" : np.std(Times, ddof = 1)}
    Data_Table["Logistic Regression"]["Time"] = delta_LR
    Data_Table["Support Vector Machine"]["Time"] = delta_SVM
               
    if Type_of_Dataset != "Linear":
        Data_Table["Logistic Regression with Mapped Feature"][f"BCE on Test Set"] = Loss(Model_LRMF.forward(X_test_MF.T), Y_test)
        Data_Table["Logistic Regression with Mapped Feature"][f"Time"] = delta_LRMF


    col = ["Hyperparams", "Train err", "Val err", "Test err", "Test BCE", "Time"]
    
    
    Run["Chosen Models"] = Data_Table
    Run["All Candidates"] = {
        "Neural Network" : NN_Json,
        "Logistic Regression" : LR_Json,
        "Support Vector Machine" : SVM_Json,
        "Logistic Regression with Mapped Feature" : LRMF_Json}

    Final_Table[Type_of_Dataset] = Run


with open("results.json", "w") as f:
    json.dump(Cleaning(Final_Table), f)

Dataset = "Circles"
Make_Plots(Final_Table[Dataset]["All Candidates"], Dataset)
plt.show()
