import numpy as np
def init_params():
    W1 = np.random.rand(32, 784) - 0.5
    b1 = np.random.rand(32, 1) - 0.5
    W2 = np.random.rand(10, 32) - 0.5
    b2 = np.random.rand(10, 1) - 0.5
    return W1, b1, W2, b2

def ReLu(Z):
    return np.maximum(0, Z)
def SoftMax(Z):
    # Subtracting the max of Z along axis=0 for numerical stability
    exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)

def forward_prop(W1,b1,W2,b2,X):
    Z1 = np.dot(W1,X)+b1
    A1 = ReLu(Z1)
    Z2 = np.dot(W2,A1)+b2
    A2 = SoftMax(Z2)
    return Z1,A1,Z2,A2
def ReLU_Derivative(Z):
    div_z=np.zeros(Z.shape)
    div_z[ Z>0]=1
    return div_z
def one_hot(Y):
    m=len(Y)
    one_hot_Y=np.zeros((10,m))
    for i in range(m):
        one_hot_Y[Y[i],i]=1
    return one_hot_Y
def backward_prop(W1,b1,W2,b2,X,Y):
    m=len(Y)
    one_hot_Y=one_hot(Y)
    Z1,A1,Z2,A2=forward_prop(W1,b1,W2,b2,X)
    dZ2=A2-one_hot_Y
    dW2=np.dot(dZ2,A1.T)/m  #1
    db2=np.sum(dZ2,axis=1,keepdims=True)/m
    dZ1=np.dot(W2.T,dZ2)*ReLU_Derivative(Z1)
    dW1=np.dot(dZ1,X.T)/m
    db1=np.sum(dZ1,axis=1,keepdims=True)/m
    return dW1,db1,dW2,db2

def update_params(W1,b1,W2,b2,dW1,db1,dW2,db2,alpha):
    W1-=alpha*dW1
    b1-=alpha*db1
    W2-=alpha*dW2
    b2-=alpha*db2
    return W1,b1,W2,b2

def get_predictions(A2):
    return np.argmax(A2,axis=0)
def get_accuracy(predictions,Y):
    return np.sum(predictions==Y)/len(Y)




