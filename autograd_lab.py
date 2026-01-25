import torch
x = torch.tensor(3.0,requires_grad=True)


y = x**2 + 2

print(f'Results (y) : {y}')

y.backward(retain_graph=True)

print(f'dy/dx : {x.grad}')

y.backward(retain_graph=True)

print(f'd2y/dx2 : {x.grad}')
