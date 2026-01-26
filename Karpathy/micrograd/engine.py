import numpy as np
class Value:
    def __init__(self,data,_children=(),_op = '',label=''):
        self.data = data
        self._prev = set(_children)
        self._op = _op
        self.grad = 0.0
        self._backward = lambda : None
        self.label = label
    
    def __add__(self,other):
        if not isinstance(other,Value):
            other = Value(other)
        out = Value(self.data + other.data,(self,other),'+')

        def _backward():
            self.grad  += 1*out.grad 
            other.grad += 1*out.grad
        out._backward = _backward
        return out
    def __mul__(self,other):
        if not isinstance(other,Value):
            other = Value(other)
        out = Value(self.data * other.data,(self,other),'*')
        def _backward():
            self.grad  += other.data*out.grad 
            other.grad += self.data*out.grad
        out._backward = _backward
        return out
    
    def __pow__(self,other):
        assert isinstance(other,(int,float))
        out = Value(self.data**other,(self,),f'**{other}')

        def _backward():
            self.grad +=other*self.data**(other-1)*out.grad
        
        out._backward = _backward

        return out

    def __rmul__(self,other):
        return self*other

    def __truediv__(self,other):
        return self * other**-1
    
    def __neg__(self):
        return self* -1

    def __sub__(self,other):
        return self + (-other)

    def __repr__(self):
        return f'Value(data={self.data})' 
    
    def __radd__(self, other):
        return self + other
    
    def relu(self):
        x = self.data
        if x > 0:
            out = Value(x,(self,),'reLU')
        else:
            out = Value(0,(self,),'reLU')
        
        def _backward():
            if x>0:
                self.grad+=out.grad*1.0 
            else :
                self.grad+= 0.0
        out._backward = _backward

        return out

    def tanh(self):
        x = self.data
        t = (np.exp(2*x)-1)/(np.exp(2*x)+1)
        out = Value(t,(self,),'tanh')
        def _backward():
            self.grad += (1-t**2)*out.grad
        
        out._backward = _backward
        
        return out
    
    def exp(self):
        x = self.data
        out = Value(np.exp(x),(self,),'exp')

        def _backward():
            self.grad = out.data * out.grad
        out._backward = _backward
        return out
    
    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0

        for node in reversed(topo):
            node._backward()            
    