import numpy as np

def ReLU(x):
    return np.maximum(x, 0)

def dReLU(x):
    return (x > 0).astype(float)  

def Sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

class Nerual_Net():
    
    def __init__(self, layers, seed):
        rng = np.random.default_rng(seed = seed)
        self.D = len(layers)
        
        self.weights = []
        self.bias = []
        max_value = [2,1]
        for i in range(1, self.D):
            # QUA1

            self.weights.append(rng.standard_normal((layers[i], layers[i-1])) * np.sqrt(max_value[-i] / layers[i-1]))
            self.bias.append(np.zeros((layers[i], 1)))
        
    
    def forward(self, X):
        self.steps = []
        for layer in range(len(self.weights)):
            self.steps.append(((self.weights[layer] @ X) + self.bias[layer]).T)
            X = ReLU(self.steps[-1]).T

        return Sigmoid(self.steps[-1])

    def Backward(self, X, Preds, Labels, Reg_Weight):    
        self.dBiases, self.dWeights = [], []
        delta = ((Preds - Labels) / len(Preds)).T
        
        for layer in range(len(self.weights) - 1, -1, -1):
            a = X if layer == 0 else ReLU(self.steps[layer - 1]) 

            self.dBiases.append(delta.sum(axis=1)[:,None])
            
            self.dWeights.append((delta @ a) + (2 * Reg_Weight * self.weights[layer]))   
            if layer > 0:
                delta = (self.weights[layer].T @ delta) * dReLU(self.steps[layer - 1]).T
        self.dBiases = self.dBiases[::-1]
        self.dWeights = self.dWeights[::-1]
    
    def Update(self, learning_rate = 1e-3):
        for i in range(len(self.weights)):

            assert (self.weights[i].shape == self.dWeights[i].shape)
            assert (self.bias[i].shape == self.dBiases[i].shape)
            
            self.weights[i] = self.weights[i] - learning_rate*self.dWeights[i]
            self.bias[i] = self.bias[i] - learning_rate*self.dBiases[i]
        


        