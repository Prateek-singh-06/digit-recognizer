import numpy as np

def save_model_weights(W1, b1, W2, b2):
    # Save each parameter to its corresponding file in the weights/ folder
    np.save('weights/W1.npy', W1)
    np.save('weights/b1.npy', b1)
    np.save('weights/W2.npy', W2)
    np.save('weights/b2.npy', b2)
    print("Weights saved successfully to weights/ folder!")

def load_model_weights():
    # Load each parameter from disk
    W1 = np.load('weights/W1.npy')
    b1 = np.load('weights/b1.npy')
    W2 = np.load('weights/W2.npy')
    b2 = np.load('weights/b2.npy')
    return W1, b1, W2, b2
