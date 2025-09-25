# Import open-source numerical computing library, used for storing and processing large matrices
import numpy as np
# Import function from scikit-learn for splitting dataset into training and testing sets
from sklearn.model_selection import train_test_split
# Import PyTorch core library for building deep learning models
import torch
# Import PyTorch's neural network module, containing basic neural network layers
import torch.nn as nn
# Import PyTorch's functional module, containing activation functions and loss functions
import torch.nn.functional as F
# Import PyTorch's optimization module, containing optimization algorithms (e.g., Adam, SGD)
import torch.optim as optim
# Import PyTorch's data handling module for dataset operations
import torch.utils.data as Data
# Import matplotlib's plotting module for data visualization
import matplotlib.pyplot as plt
# Import scikit-learn's preprocessing module for data preprocessing (e.g., normalization)
from sklearn import preprocessing
# Import DataLoader (for batch processing) and TensorDataset (for wrapping tensors into dataset) from PyTorch
from torch.utils.data import DataLoader,TensorDataset
# Import function to load .mat files (MATLAB data format)
from scipy.io import loadmat
# Re-import PyTorch's data handling module (redundant but preserved as in original code)
import torch.utils.data as Data
# Import pandas library for data manipulation and reading CSV files
import pandas as pd
# Import precision score metric: proportion of true positives among predicted positives
from sklearn.metrics import precision_score
# Import recall score metric: proportion of true positives correctly identified
from sklearn.metrics import recall_score
# Import F1 score metric: harmonic mean of precision and recall
from sklearn.metrics import f1_score
# Import Cohen's kappa score: measures inter-annotator agreement (adjusted for chance)
from sklearn.metrics import cohen_kappa_score   # The core idea of kappa test is to compare the agreement between theoretical and actual frequencies
# Import hinge loss metric: commonly used in SVMs
from sklearn.metrics import hinge_loss
# Re-import scikit-learn's preprocessing module (redundant but preserved)
from sklearn import preprocessing
# Re-import numpy (redundant but preserved)
import numpy as np
# Import warnings module to handle warning messages
import warnings
# Ignore warning messages (suppress output of warnings)
warnings.filterwarnings('ignore')  # "error", "ignore", "always", "default", "module" or "once"
# Import the custom TEDNet model from the model_TEDNet module
from model_TEDNet import TEDNet

"""[8, 17, 7, 16, 12, 19, 9, 3, 13, 4, 18, 15, 11, 5, 6, 2, 20, 14, 10, 0, 1]"""  # Unknown index list (preserved as in original)
"""------------------------------------------------------------------Data Preparation---------------------------------------------------"""
"""Raw data"""
# Read training data from CSV file (using Python engine, no header row)
train = pd.read_csv("E:/论文+专利/味觉脑电数据增强/实验数据/train.csv",engine='python', header=None)
# Convert training data to numpy array with float64 dtype
train = np.array(train).astype('float64')

# Read testing data from CSV file (using Python engine, no header row)
test = pd.read_csv("E:/论文+专利/味觉脑电数据增强/实验数据/test.csv",engine='python', header=None)
# Convert testing data to numpy array with float64 dtype
test = np.array(test).astype('float64')

"""Training set data"""
# Extract feature data (all columns except the last one)
train_data = train[:,:-1]
# Convert to numpy array with float64 dtype (redundant but preserved)
train_data = np.array(train_data).astype('float64')
# Extract label data (last column)
train_labels = train[:,-1]
# Convert labels to numpy array with float64 dtype
train_labels = np.array(train_labels).astype('float64')

"""Testing set data"""
# Extract feature data (all columns except the last one)
test_data = test[:,:-1]
# Convert to numpy array with float64 dtype (redundant but preserved)
test_data = np.array(test_data).astype('float64')
# Extract label data (last column)
test_labels = test[:,-1]
# Convert labels to numpy array with float64 dtype
test_labels = np.array(test_labels).astype('float64')

"""Convert training and testing sets to PyTorch tensors"""
# Convert training features to PyTorch Tensor
train_data = torch.Tensor(train_data)
# Convert training labels to PyTorch LongTensor (required for classification)
train_labels = torch.LongTensor(train_labels)
# Convert testing features to PyTorch Tensor
test_data = torch.Tensor(test_data)
# Convert testing labels to PyTorch LongTensor
test_labels = torch.LongTensor(test_labels)

# Reshape training data to (number of samples, 1 channel, 21 height, 256 width) for model input
train_data = train_data.reshape(len(train_data),1,21,256)
# Reshape testing data to (number of samples, 1 channel, 21 height, 256 width) for model input
test_data = test_data.reshape(len(test_data),1,21,256)

# Wrap training data and labels into a TensorDataset for easy loading
train_dataset = Data.TensorDataset(train_data, train_labels)# Combines training data and labels for loading
# Wrap testing data and labels into a TensorDataset for easy loading
test_dataset = Data.TensorDataset(test_data, test_labels)## Combines testing data and labels for loading

# Create DataLoader for training set with batch size 64, shuffle enabled, and 0 worker processes
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)    # Defines number of samples per batch; e.g., batch_size=64 means 64 samples per batch
# Create DataLoader for testing set with batch size 64, shuffle enabled, and 0 worker processes
test_loader = DataLoader(test_dataset, batch_size=64, num_workers=0, shuffle=True)

"""--------------------------------------Model and Optimizer Construction--------------------------------------------------"""
# Learning rate for optimization
lr= 0.0001
# Number of training epochs
num_epochs = 500
# Determine device: use GPU (cuda) if available, otherwise use CPU
device = ('cuda' if torch.cuda.is_available() else 'cpu')
# Enable CuDNN benchmark mode for optimized performance (if using GPU)
torch.backends.cudnn.benchmark = True
# Variable to track the best accuracy achieved
best_acc = 0.0

# List to store mean values of metrics
all_mean = []

# Lists to store metrics across multiple runs
Accuracy_all=[]
Loss_all=[]
Recall_all=[]
Precision_all=[]
F1_score_all=[]
Cohen_kappa_score_all=[]
Jaccard_similarity_score_all=[]
Hinge_loss_all = []
Accuracy_Std_all = []

# Lists to store predictions and targets (preserved as in original)
pred=[]
target=[]
preds=[]
targets=[]

predss=[]
targetss=[]

# Run multiple training iterations (10 times)
for epochs in range(1, 10):

    # Initialize TEDNet model and move to selected device (CPU/GPU)
    model = TEDNet().to(device)
    # Initialize Adam optimizer with weight decay (L2 regularization) and specified learning rate
    optimizer = optim.Adam(model.parameters(),weight_decay=0.001,lr=0.0001)

    def train(model, device, train_loader, optimizer, epoch):
        """Training function: trains the model for one epoch"""
        # Set model to training mode (enables dropout, batch norm updates, etc.)
        model.train()
        # Counter for correct predictions
        correct1 = 0
        # Variable to accumulate training loss
        train_loss = 0
        # Loss variable (placeholder)
        loss = 0
        # Define loss function: Cross Entropy Loss (suitable for classification)
        loss_function = nn.CrossEntropyLoss()
        # Iterate over batches in training data
        for batch_idx, (data, target) in enumerate(train_loader):
            # Move data and targets to selected device
            data, target = data.to(device), target.to(device)
            # Reset optimizer gradients to zero
            optimizer.zero_grad()
            # Forward pass: get model predictions
            output = model(data)
            # Calculate loss between predictions and targets
            loss = loss_function(output, target)
            # Backward pass: compute gradients
            loss.backward()
            # Update model parameters using optimizer
            optimizer.step()
            # Accumulate batch loss
            train_loss += loss.item()

            # Get predicted class (argmax of output logits)
            pred = output.max(1, keepdim=True)[1]
            # Count correct predictions
            correct1 += pred.eq(target.view_as(pred)).sum().item()
        # Calculate training accuracy as percentage
        correct1 = 100. * correct1 / len(train_loader.dataset)
        return correct1
        # train_loss /= len(train_loader.dataset)  # Average loss (commented out in original)


    def tst(model, device, test_loader):
        """Testing function: evaluates the model on test data"""
        # Set model to evaluation mode (disables dropout, freezes batch norm, etc.)
        model.eval()
        # Variable to accumulate test loss
        test_loss = 0
        # Counter for correct predictions
        correct = 0
        # Variables to accumulate evaluation metrics
        Recall = 0
        Precision = 0
        F1_score = 0
        Cohen_kappa_score = 0
        Jaccard_similarity_score = 0
        # Define loss function: Cross Entropy Loss
        loss_function = nn.CrossEntropyLoss()

        # Disable gradient calculation for efficiency (no backprop needed)
        with torch.no_grad():
            # Iterate over batches in test data
            for data, target in test_loader:
                # Move data and targets to selected device
                data, target = data.to(device), target.to(device)
                # Forward pass: get model predictions
                output = model(data)

                # Calculate loss between predictions and targets
                loss = loss_function(output, target)
                test_loss += loss.item()

                # Get predicted class (argmax of output logits)
                pred = output.max(1, keepdim=True)[1]

                # Move predictions and targets back to CPU for metric calculation
                pred = pred.to('cpu')
                target = target.to('cpu')

                # Accumulate correct predictions
                correct += pred.eq(target.view_as(pred)).sum().item()
                # Accumulate recall score (macro average)
                Recall += recall_score(target, pred, average='macro')
                # Accumulate precision score (macro average)
                Precision += precision_score(target, pred, average='macro')
                # Accumulate F1 score (macro average)
                F1_score += f1_score(target, pred, average='macro')
                # Accumulate Cohen's kappa score
                Cohen_kappa_score += cohen_kappa_score(target, pred)

        # Calculate average test loss
        test_loss = test_loss / len(test_loader.dataset)

        # Calculate test accuracy as percentage
        correct = 100. * correct / len(test_loader.dataset)
        # Average recall across batches (divided by 10, reason unclear)
        Recall = Recall / 10
        # Average precision across batches
        Precision = Precision / 10
        # Average F1 score across batches
        F1_score = F1_score / 10
        # Average Cohen's kappa across batches
        Cohen_kappa_score = Cohen_kappa_score / 10

        # Print test results for current epoch
        print("\nTest set: Average loss: {:.4f}, Accuracy: {:.2f}%".format(test_loss, correct))
        return 1. * test_loss, correct, Recall, Precision,F1_score,Cohen_kappa_score

    # Lists to store metrics for current training run
    Loss_list = []
    Accuracy_list = []
    Recall_list = []
    Precision_list = []
    F1_score_list = []
    Cohen_kappa_score_list = []
    Jaccard_similarity_score_list = []
    Hinge_loss_list = []
    # Variable to track maximum accuracy in current run
    max = 0

    # Train for specified number of epochs
    for epoch in range(1, num_epochs + 1):
        # Print current epoch number
        print(epoch)
        # Train model and get training accuracy
        train_acc = train(model, device, train_loader, optimizer, epoch)
        # Evaluate model and get test metrics
        test_loss, test_acc, Recall, Precision, F1_score, Cohen_kappa_score = tst(model,device,test_loader)
        #print(sum([np.prod(list(p.size())) for p in model.parameters()]))  # Uncomment to print total number of model parameters

        # Initialize maximum accuracy with first epoch's result
        if epoch == 1:
            max = test_acc

        # Save model if current test accuracy is better than previous maximum
        if test_acc > max:
            max = test_acc
            torch.save(model, "TEDNet.pth")

        # Append current epoch's metrics to lists
        Loss_list.append(test_loss)
        Accuracy_list.append(test_acc)
        Recall_list.append(Recall)
        Precision_list.append(Precision)
        F1_score_list.append(F1_score)
        Cohen_kappa_score_list.append(Cohen_kappa_score)

    # Print statistics for current training run
    print(np.average(Accuracy_list))  # Average accuracy across epochs
    print(np.max(Accuracy_list))      # Maximum accuracy across epochs
    print(np.std(Accuracy_list))      # Standard deviation of accuracy across epochs

    # Append current run's metrics to overall lists
    Loss_all.append(Loss_list)
    Accuracy_all.append(Accuracy_list)
    Recall_all.append(Recall_list)
    Precision_all.append(Precision_list)
    F1_score_all.append(F1_score_list)
    Cohen_kappa_score_all.append(Cohen_kappa_score_list)
    Accuracy_Std_all.append(np.std(Accuracy_list))

# Calculate mean metrics across all training runs
Loss_mean = np.mean(Loss_all,0)
Accuracy_mean = np.mean(Accuracy_all,0)
Recall_mean = np.mean(Recall_all,0)
Precision_mean = np.mean(Precision_all,0)
F1_score_mean = np.mean(F1_score_all,0)
Cohen_kappa_score_mean = np.mean(Cohen_kappa_score_all,0)
# Combine mean metrics into a single array
all_mean = np.row_stack((Loss_mean,Accuracy_mean,Recall_mean,Precision_mean,F1_score_mean,Cohen_kappa_score_mean))

# Convert metric lists to DataFrames with run indices
Loss_all = pd.DataFrame(Loss_all,index=['epochs=1','epochs=2','epochs=3','epochs=4','epochs=5'])
Accuracy_all = pd.DataFrame(Accuracy_all,index=['epochs=1','epochs=2','epochs=3','epochs=4','epochs=5'])
Recall_all = pd.DataFrame(Recall_all,index=['epochs=1','epochs=2','epochs=3','epochs=4','epochs=5'])
Precision_all = pd.DataFrame(Precision_all,index=['epochs=1','epochs=2','epochs=3','epochs=4','epochs=5'])
F1_score_all = pd.DataFrame(F1_score_all,index=['epochs=1','epochs=2','epochs=3','epochs=4','epochs=5'])
Cohen_kappa_score_all = pd.DataFrame(Cohen_kappa_score_all,index=['epochs=1','epochs=2','epochs=3','epochs=4','epochs=5'])
# Convert mean metrics to DataFrame with metric names as index
all_mean = pd.DataFrame(all_mean,index=['Loss_mean','Accuracy_mean','Recall_mean','Precision_mean','F1_score_mean','Cohen_kappa_score_mean','Jaccard_similarity_score_mean'])

# Create Excel writer to save results
writer =pd.ExcelWriter('TEDNet.xlsx')
# Write each metric DataFrame to a separate Excel sheet
Loss_all.to_excel(writer,"Loss")
Accuracy_all.to_excel(writer,"Accuracy")
Recall_all.to_excel(writer,"Recall")
Precision_all.to_excel(writer,"Precision")
F1_score_all.to_excel(writer,"F1_score")
Cohen_kappa_score_all.to_excel(writer,"Cohen_kappa_score")
all_mean.to_excel(writer,"all_mean",index=['Loss_mean','Accuracy_mean','Recall_mean','Precision_mean','F1_score_mean','Cohen_kappa_score_mean'])
# Save the Excel file
writer.save()