import numpy as np
import pandas as pd
from model import init_params, forward_prop, backward_prop, update_params, get_predictions, get_accuracy
from save_weights import save_model_weights


data = pd.read_csv('data/digit-recognizer/train.csv')
data = np.array(data)
m,n=data.shape
np.random.shuffle(data)
data_test=data[0:1000].T
data_train=data[1000:m].T
Y_test=data_test[0]
X_test=data_test[1:n]
Y_train=data_train[0]
X_train=data_train[1:n]
X_test=X_test/255.0
X_train=X_train/255.0


def gradient_descent(X,Y,epochs,alpha):
    W1,b1,W2,b2=init_params()
    for i in range(epochs):
        Z1,A1,Z2,A2=forward_prop(W1,b1,W2,b2,X)
        dW1,db1,dW2,db2=backward_prop(W1,b1,W2,b2,X,Y)
        W1,b1,W2,b2=update_params(W1,b1,W2,b2,dW1,db1,dW2,db2,alpha)
        if i%10==0:
            print("Accuracy:", get_accuracy(get_predictions(A2), Y))
    return W1,b1,W2,b2

W1,b1,W2,b2=gradient_descent(X_train,Y_train,1000,0.1)
save_model_weights(W1, b1, W2, b2)


# Evaluate on unseen validation data
_,_,_,A2=forward_prop(W1,b1,W2,b2,X_test)
test_preds=get_predictions(A2)
test_accuracy = get_accuracy(test_preds, Y_test)

print("\nTest Set Accuracy:", test_accuracy * 100, "%")