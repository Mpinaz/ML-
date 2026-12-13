import numpy as np

def Sigmoid(x):
    return 1 / (1 + np.exp(-x))

class Logistic_Reg():
    def __init__(self, dim):
        self.weights = np.zeros((dim, 1))
        self.bias = 0

    def forward(self, x):
        self.z = self.weights.T @ x + self.bias
        return Sigmoid(self.z)
    
    def Backward(self, x, Pred, label, Reg_Weight):
        Pred = Pred.reshape(-1)
        label = label.reshape(-1)

        n = len(Pred)
        err = (Pred - label)[:,None]
        self.dBias = np.sum(err / n)
        self.dWeights = (x.T @ err) / n + 2 * Reg_Weight * self.weights
        
        
    def Update(self, learning_rate):
        
        assert (self.weights.shape == self.dWeights.shape)
        assert np.shape(self.bias) == np.shape(self.dBias)
        
        self.weights = self.weights - learning_rate*self.dWeights
        self.bias = self.bias - learning_rate*self.dBias