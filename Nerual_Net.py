import numpy as np
rng = np.random.default_rng(39)

def ReLU(x):
    x = np.maximum(x, 0)
    return x

def dReLU(x):
    x = np.maximum(x, 0)
    idx = np.where(x != 0)[0]
    x[idx] = 1
    return x

def Loss(pred, label):
    return -1 * (label * np.log(pred + 1e-8) + (1 - label) * np.log(1-pred + 1e-8))  

def dLoss(pred, label):
    return -1 * ((label / (pred + 1e-8)) + ((1 - label) / (1 - pred + 1e-8)))

def Sigmoid(z):
    return 1 / (1 + np.exp(-1 * z))

class Nerual_Net():
    
    def __init__(self, layers):
        
        self.D = len(layers)
        
        self.weights = []
        self.biases = []
        
        for i in range(1, self.D):
            # QUA1

            self.weights.append(np.random.rand(layers[i],layers[i - 1]) * (2/layers[i]))
            self.biases.append(np.random.rand(layers[i]))

            print(f"Creato Layer con {self.weights[-1].shape} Matrice di pesi e \n{self.biases[-1].shape} Biases")
        
    
    def forward(self, x):
        self.steps = []
        for layer in range(len(self.weights)):
            self.steps.append(self.weights[layer] @ x + self.biases[layer])
            x = ReLU(self.steps[-1])
        
        return Sigmoid(self.steps[-1])

    def Backward(self, x, Pred, label, dLoss, learning_rate):
        dBiases, dWeights = [], []
        delta = None
        
        
        # Da sistemare
        for layer in range(len(self.weights), 0, -1):
            delta = dLoss(Pred, label) if delta == None else self.weights[layer].T @ delta * dReLU(self.steps[layer - 1])

            # Update Bias
            dBiases.append(delta)
            
            # Update Weight Matrix
            a = ReLU(self.steps[layer - 1])[:,None]
            dWeights.append(delta @ a)
       
        delta = self.weights[1].T @ delta * dReLU(x)
        # Last Update Bias
        dBiases.append(delta)
        # Last Update Weight Matrix
        a = ReLU(x)[:,None]
        dWeights.append(delta @ a)   
        
        self.Update( dWeights[::-1], dBiases[::-1], learning_rate)
    
    
    def Update(self, dWeights, dBiases, learning_rate = 1e-3):
        
        for i in range(len(self.weights)):
            self.weights[i] = self.weights[i] - learning_rate*dWeights[i]
            self.biases[i] = self.biases[i] - learning_rate*dBiases[i]
        


        