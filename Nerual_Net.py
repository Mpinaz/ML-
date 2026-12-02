import numpy as np


def ReLU(x):
    return np.maximum(x, 0)

def dReLU(x):
    return (x > 0).astype(float)

def Loss(pred, label):
    return (-1/len(pred)) * np.sum(label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8))  

def dLoss(pred, label):
    return (-1/len(pred)) * (-1 * label / (pred + 1e-8)) + ((1 - label) / (1 - pred + 1e-8))

def Sigmoid(z):
    return 1 / (1 + np.exp(-1 * z))

class Nerual_Net():
    
    def __init__(self, layers, seed):
        rng = np.random.default_rng(seed = seed)
        self.D = len(layers)
        
        self.weights = []
        self.biases = []
        
        for i in range(1, self.D):
            # QUA1

            self.weights.append(rng.standard_normal((layers[i], layers[i-1])) * ((2 / i) / layers[i-1]))
            self.biases.append(np.zeros((layers[i], 1)))

            print(f"Creato Layer con {self.weights[-1].shape} Matrice di pesi e \n{self.biases[-1].shape} Biases")
        
    
    def forward(self, X):
        self.steps = []
        for layer in range(len(self.weights)):
            self.steps.append((self.weights[layer] @ X.T + self.biases[layer]).T)
            X = ReLU(self.steps[-1])
        
        return Sigmoid(self.steps[-1])

    def Backward(self, X, Preds, Labels, lr):    
        dBiases, dWeights = [], []
        N = X.shape[0]
        delta = ((Preds - Labels) / N).T

        for layer in range(len(self.weights) - 1, -1, -1):
            a = X if layer == 0 else ReLU(self.steps[layer - 1]) 

            dBiases.append(delta.sum(axis=1)[:,None])
            dWeights.append(delta @ a)   

            if layer > 0:
                delta = (self.weights[layer].T @ delta) * dReLU(self.steps[layer - 1]).T

        self.Update(dWeights[::-1], dBiases[::-1], lr)
    
    
    def Update(self, dWeights, dBiases, learning_rate = 1e-3):
        for i in range(len(self.weights)):
            self.weights[i] = self.weights[i] - learning_rate*dWeights[i]
            self.biases[i] = self.biases[i] - learning_rate*dBiases[i]
        


        