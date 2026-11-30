import numpy as np


def ReLU(x):
    x = np.maximum(x, 0)
    return x

def dReLU(x):
    x = np.maximum(x, 0)
    idx = np.where(x != 0)[0]
    x[idx] = 1
    return x

def Loss(pred, label):
    return -1 * (label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8))  

def dLoss(pred, label):
    return -1 * (label / (pred + 1e-8)) + ((1 - label) / (1 - pred + 1e-8))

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

            self.weights.append(rng.standard_normal((layers[i], layers[i-1])) * ((2 * i) / layers[i-1]))
            self.biases.append(np.zeros((layers[i])))

            print(f"Creato Layer con {self.weights[-1].shape} Matrice di pesi e \n{self.biases[-1].shape} Biases")
        
    
    def forward(self, x):
        self.steps = []
        for layer in range(len(self.weights)):
            self.steps.append(self.weights[layer] @ x + self.biases[layer])
            x = ReLU(self.steps[-1])
        
        return Sigmoid(self.steps[-1])

    def Backward(self, x, Pred, label, learning_rate):
        dBiases, dWeights = [], []
        delta = dLoss(Pred, label) * Pred * (1 - Pred)
        
        
        # Da sistemare
        for layer in range(len(self.weights) - 1, -1, -1):
            
            a = x if layer == 0 else ReLU(self.steps[layer - 1])
            # Update Bias
            dBiases.append(delta)
            
            # Update Weight Matrix
            dWeights.append(np.outer(delta, a)) 

            if layer > 0:
                delta = (self.weights[layer].T @ delta) * dReLU(self.steps[layer - 1])


        
        self.Update( dWeights[::-1], dBiases[::-1], learning_rate)
    
    
    def Update(self, dWeights, dBiases, learning_rate = 1e-3):
        
        for i in range(len(self.weights)):
            self.weights[i] = self.weights[i] - learning_rate*dWeights[i]
            self.biases[i] = self.biases[i] - learning_rate*dBiases[i]
        


        