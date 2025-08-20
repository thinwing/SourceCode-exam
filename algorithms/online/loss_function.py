import numpy as np
import configuration.config as config

class loss_func():
    def __init__(self, x, alpha):
        self.x = x
        # if isinstance(alpha, (int, float)):
        #     self.alpha = alpha
        # else:
        #     self.alpha = alpha[1] - alpha[0]
        self.alpha = alpha

    def pinball(self, gamma):
        if self.x > 0:
            result = self.alpha
            
        elif self.x < 0:
            result = self.alpha - 1
        
        else:
            result = self.x

        return result

    def pinball_moreau(self, gamma):
        x = self.x / gamma
        #print(x)
        #print(self.alpha)
        if x > self.alpha:
            result = self.alpha
        
        elif x < self.alpha - 1:
            result = self.alpha - 1
        
        else:
            result = x

        return result

    def pinball_smooth_relax(self, gamma):
        
        result = self.alpha - (1 / (1 + np.exp(self.x / gamma)))
        
        return result

    def pinball_huberized(self, gamma):
        # x = grad / delta
        x = self.x / gamma

        if x >= 1:
            result = self.alpha
        
        elif x <= -1:
            result = self.alpha - 1
        
        elif x < 0:
            result = (1 - self.alpha) * x
        
        else:
            result = self.alpha * x

        return result
    
def updating(output, kernel_vector, step_size, alpha, kernel_weight, loss):
    #print(kernel_weight.T.shape)
    grad_temp = (output - np.dot(kernel_weight.T, kernel_vector))
    #print(output)
    #print(np.dot(kernel_weight.T, kernel_vector))
    #print(grad_temp)
    
    if grad_temp.ndim == 1:
        ls = loss_func(x=grad_temp[0], alpha=alpha)
    else:
        ls = loss_func(x=grad_temp[0,0], alpha=alpha)
    kernel_weight_update = step_size * eval('ls.' + loss['loss'])(loss['gamma']) * kernel_vector
    # print(kernel_weight_update.shape)
    
    kernel_weight_new = kernel_weight + kernel_weight_update.reshape(-1,1)
    
    kernel_weight_new = (1-config.step_size*config.smooth)*kernel_weight + kernel_weight_update.reshape(-1,1)
        #kokoiran
    #print(kernel_weight_update)
    #kernel_weight_new = kernel_weight + kernel_weight_update
    
    #print('weight')
    #print(kernel_weight_new)
    return kernel_weight_new