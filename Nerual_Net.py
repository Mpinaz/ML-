import numpy as np
np.random.default_rng(39)

def Activation(x):
    for el in x:
        el = max(el, 0)
    return x

class Nerual_Net():
    
    def __init__(self, layers):
        
        self.D = len(layers)
        
        self.weights = []
        self.biases = []
        
        for i in range(1, self.D):
            self.weights.append(np.random.rand(layers[i],layers[i-1]))
            self.biases.append(np.random.rand(layers[i]))

            print(f"Creato Layer con {self.weigths[-1].size()} Matrice di pesi e \n{self.biases[-1].size()} Biases")
        
    
    def forward(self, x):
        self.steps = []
        for layer in range(self.D):
            self.steps.append(self.weights[layer] * x + self.biases[layer])
            x = Activation(self.steps[-1])
        
        return self.steps[-1]

    def Backward(self, Pred, label, dLoss):
        dBiases, dWeights = [], []
        delta = None
        for layer in range(self.D, 0, -1):
            delta = dLoss(Pred, label) if layer == self.D else self.weights[layer]*delta

            # Update Bias
            dBiases.append(delta)
            
            # Update Weight Matrix
            a = Activation(self.steps[layer - 1])[:,None]
            dWeights.append(delta*a)
    
    def Update(self, dBiases, dWeights, learning_rate):
        
        for i in range(self.D):
            self.weights[i] = self.weights[i] - learning_rate*dWeights[i]
            self.biases[i] = self.biases[i] - learning_rate*dBiases[i]
        


        