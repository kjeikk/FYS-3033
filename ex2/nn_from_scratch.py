import numpy as np 
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt 
from sklearn.metrics import accuracy_score

X, y = make_moons(n_samples= 2000, noise = 0.2, random_state=42)
print(X)
print(y)

# plotting full dataset
plt.figure(figsize=(5, 10))
plt.scatter(X[:,0], X[:,1], c = y, s = 30, alpha = 0.76)      # c = y, color according to classs
plt.title("Two Moons Dataset")
plt.xlabel("Feat 1")
plt.ylabel("Feat 2")
plt.show()

# splitting dataset
# 50% train + 50% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.5, random_state=42
)


# issue: output will be 2 outputs!!!!! so loss function needs to be able
# to calculate loss and y data needs to be dimension (1000, 2) since softmax outputs probs for both classes

# creating mlp with 2 hidden layers, output layers iwht 2 neurons and softmax output
# loss function: cross entropy loss
# hidden layer activ: relu or sigmoid or tanh 
# vital functions

def one_hot(y, num_classes): 
    Y =np.zeros((y.size, num_classes))
    Y[np.arange(y.size), y] = 1
    return Y 
num_classes = 2

y_train_oh = one_hot(y_train, num_classes)
y_test_oh = one_hot(y_test, num_classes)

def relu(z):
    return np.maximum(0.0, z)          # relu for hidden layer

def relu_deriv(z):
    return (z > 0).astype(float)       # derivative of relu

def sigmoid(z):
    return 1 / (1 + np.exp(-z))        # sigmoid for output layer

def sigmoid_deriv(A): 
    return A * (1 - A)

def softmax(x): 
    z = x - np.max(x, axis = -1, keepdims =True)
    num = np.exp(z)
    den = np.sum(num, axis = -1, keepdims = True)
    return num / den  

def cost(y, yhat):                     # cross entropy func
    ebs = 1e-9                    
    return (-np.mean(np.sum(y * np.log(yhat + ebs), axis = -1)))


np.random.seed(42)
n_inputs = X_train.shape[1]
n_hidden =10
n_outputs = 2

w1 = np.random.randn(n_inputs, n_hidden) * 0.01
b1 = np.zeros((1, n_hidden))

w2 = np.random.randn(n_hidden, n_outputs) * 0.01 
b2 = np.zeros((1, n_outputs))

def  forward(x): 
    z1 = x @ w1 + b1 
    a1 = relu(z1)           # using relu
    z2 = a1 @ w2 + b2
    a2 = softmax(z2)
    
    return z1, a1, a2 

def backward(X, y, z1, a1, a2): 
    m = X.shape[0]
    
    # output layer
    dz2 = a2 - y
    dw2 = (a1.T @ dz2) / m
    db2 = np.mean(dz2, axis =  0, keepdims = True)
    
    # hidden layers
    da1 = dz2 @ w2.T
    dZ1 = da1 * relu_deriv(z1)
    dW1 = (X.T @ dZ1) / m
    db1 = np.mean(dZ1, axis=0, keepdims=True)

    return dW1, db1, dw2, db2

lr = 0.1 
epochs = 1000
for epoch in range(epochs): 
    z1, a1, a2 = forward(X_train)
    loss = cost(y_train_oh, a2)
    dw1, db1, dw2, db2 = backward(
        X_train, y_train_oh, z1, a1, a2
    )
    
    w1 -= lr * dw1 
    b1 -= lr * db1 
    w2 -= lr * dw2 
    b2 -= lr * db2 

    if epoch % 100 == 0: 
        print(f" epoch {epoch},loss: {loss:.4f}")
        
    def predict(x): 
        _, _, a2 = forward(x)
        return np.argmax(a2, axis =1)
    
    y_pred = predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("testacc:", acc)