import numpy as np

def Sigmoid(x):
    return 1 / (1 + np.exp(-x))

def Loss(pred, label):
    pred = pred.reshape(-1)
    label = label.reshape(-1)
    return ((-1/len(pred)) * (label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8)))[0]

class Logistic_Reg():
    def __init__(self, dim):
        self.weights = np.zeros((dim, 1))
        self.bias = np.random.rand()

    def forward(self, x):
        self.z = self.weights.T @ x + self.bias
        return Sigmoid(self.z)
    
    def Backward(self, x, Pred, label, learning_rate, Reg_Weight):
        Pred = Pred.reshape(-1)
        label = label.reshape(-1)

        n = len(Pred)
        err = (Pred - label)[:,None]
        dBias = np.sum(err / n)

        dWeights = (x.T @ err) / n + 2 * Reg_Weight * self.weights
        
        self.Update(dWeights, dBias, learning_rate)

    def Update(self, dWeights, dBias, learning_rate):
        self.weights = self.weights - learning_rate*dWeights
        self.bias = self.bias - learning_rate*dBias