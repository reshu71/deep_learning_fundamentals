import torch

# 1. DATA
# Input (x) and Target (y_true)
x = torch.tensor(3.0)
y_true = torch.tensor(6.0)

# 2. MODEL (The Brain)
# We want to learn 'w' such that x * w = y_true.
# We initialize w randomly. requires_grad=True is mandatory for learning.
w = torch.tensor(1.0, requires_grad=True)

lr = 0.01

for epoch in range(20):

    #1 forward pass
    y_pred = w*x

    #2 loss calculate

    loss = (y_pred-y_true)**2

    #3 call loss backward

    loss.backward()

    #4 update weights

    with torch.no_grad():
        w  -= lr*w.grad
    
    #5 zero out the grads or flush it

    w.grad.zero_()

    #logs

    if epoch % 5==0:
        print(f'epoch : {epoch}')

print(w)
