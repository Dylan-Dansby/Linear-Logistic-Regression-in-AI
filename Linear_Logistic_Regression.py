# Dylan Dansby, Logistic/Linear Regression AI Model, 3/9/26

#Logistic Regression
import numpy as np
import pandas as pd 
from matplotlib import pyplot as plt

try:
    df = pd.read_csv("data_nonlinear.csv")
except FileNotFoundError:
    print("Data File Not Found")
    exit()
    
#Initialize the graph used to show data
plt.figure(figsize=(10,5))
plt.scatter(df["X"],df["Y"], color = "blue",marker="o")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Non-Linear Data")
plt.grid(True)
plt.show()

#Assign values to Arrays named after their respetcive tables
X = df["X"].values
Y = df["Y"].values
n = len(X)


learning_rate = 0.000001
epochs = 10000

a,b,c,d = 0,0,0,0

#Track past predictions
history = {
    "a":[],
    "b":[],
    "c":[],
    "d":[],
    "loss":[]
}
#Training Loop
for epoch in range(epochs):
    #Make predictions
    Y_pred = a*(X**3) + b*(X**2) + c*(X) + d
    
    #Calculate the Loss of each prediction
    Loss = np.mean((Y_pred-Y)**2)
    
    #Calculate the Error margin on each prediction
    Error = (Y_pred-Y)
    
    #Calculate variable gradients every iteration
    a_grad = (2/n)*np.sum(Error*(X**3))
    b_grad = (2/n)*np.sum(Error*(X**2))
    c_grad = (2/n)*np.sum(Error*(X))
    d_grad = (2/n)*np.sum(Error)
    
    #Adjust variable gradients
    a=a-(a_grad*learning_rate)
    b=b-(b_grad*learning_rate)
    c=c-(c_grad*learning_rate)
    d=d-(d_grad*learning_rate)
    
    #Add them to the history table
    history["a"].append(a)
    history["b"].append(b)
    history["c"].append(c)
    history["d"].append(d)
    history["loss"].append(Loss)
    
    #Print progress every 1000 iterations
    if(epoch+1)%1000==0:
        print(f"Epoch: {epoch+1}/{epochs} - Loss: {Loss:.6f}")
        print(f"a:{a:.6f}, b:{b:.6f}, c:{c:.6f}, d:{d:.6f},")
        
print("Final Results (Logistic)")
print(f"a = {a}")
print(f"b = {b}")
print(f"c = {c}")
print(f"d = {d}")
print(f"Final Loss = {Loss}")

#Graph for Visualization
plt.figure(figsize=(10,5))
plt.scatter(range(len(history["loss"])),history["loss"])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss over Iterations")
plt.grid(True)
plt.show()
#END OF NON-lINEAR REGRESSION SEGMENT



#LINEAR REGRESION 
try:
    df_lin = pd.read_csv("data_two_variables.csv")
except FileNotFoundError:
    print("Linear Data File not found")
    exit()
    
plt.figure(figsize=(10,5))
plt.scatter(df_lin["X1"],df_lin["X2"],color="blue",marker="o")
plt.xlabel("x")
plt.ylabel("y")
plt.title("2 Variable Data")
plt.grid(True)
plt.show()

#Assign values to Arrays named after their respetcive tables
X1 = df_lin["X1"].values
X2 = df_lin["X2"].values
Y = df_lin["Y"].values
n = len(Y)

learning_rate = 0.000001
epochs = 10000

a,b,c = 0,0,0

#Track past predictions
history_lin = {
    "a":[],
    "b":[],
    "c":[],
    "loss":[]
}

#Training Loop
for epoch in range(epochs):
    Y_pred_lin = a * X1 + b * X2 + c
    
    Loss_lin = np.mean(Y_pred_lin-Y)**2
    
    Error = (Y_pred_lin-Y)
    
    a_grad_lin = (2/n) * np.sum(Error * X1)
    b_grad_lin = (2/n) * np.sum(Error * X2)
    
    
    a=a-(a_grad_lin*learning_rate)
    b=b-(b_grad_lin*learning_rate)
    
    
    history_lin["a"].append(a)
    history_lin["b"].append(b)
    history_lin["loss"].append(Loss_lin)
    
    if(epoch+1)%1000 == 0:
        print(f"Epoch:{epoch+1}/{epoch}- Loss:{Loss_lin:.6f}")
        print(f"a:{a:.6f}, b:{b:.6f}")
        
print("Final results (Linear)")
print(f"X1 = {X1}")
print(f"X2 = {X2}")
print(f"Final Loss={Loss_lin}")

plt.figure(figsize=(10,5))
plt.scatter(range(len(history_lin["loss"])), history_lin["loss"])
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Loss over Iterations')
plt.grid(True)
plt.show()
