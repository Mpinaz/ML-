import numpy as np

def Sigmoid(x):
    return 1 / (1 + np.exp(-x))

def Loss(pred, label):
    return -1 * (label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8))

def dLoss(pred, label):
    return -1 * (label / (pred + 1e-8)) + ((1 - label) / (1 - pred + 1e-8))

class Logistic_Reg():
    def __init__(self, dim):
        self.weights = np.random.rand(dim)
        self.bias = np.random.rand(1)

    def forward(self, x):
   
        self.z = self.weights @ x + self.bias
        return Sigmoid(self.z)
    
    def Backward(self, x, Pred, label, learning_rate):

        dBias = Pred - label
        dWeights = dBias * x
        
        self.Update(dWeights, dBias, learning_rate)

    def Update(self, dWeights, dBias, learning_rate = 1e-3):
        self.weights = self.weights - learning_rate*dWeights
        self.bias = self.bias - learning_rate*dBias