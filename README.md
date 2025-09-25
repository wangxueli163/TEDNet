1. Model Definition Code (model_TEDNet.py)
This code defines a deep learning model named TEDNet, which integrates Convolutional Neural Networks (CNN), attention mechanisms, and Transformer architecture for specialized task processing (e.g., taste EEG signal classification). The key components are structured as follows:
Core Dependencies: Utilizes numpy for numerical operations, torch and torch.nn for building neural networks, sklearn for auxiliary functions, and ml_collections for managing model configurations.
Configuration Setup: The config() function initializes hyperparameters (e.g., patch size, hidden dimension, number of attention heads) that govern model architecture and behavior.
Attention Mechanisms:
ChannelAttention: Learns channel-wise importance weights using average and max pooling followed by 1x1 convolutions, enhancing discriminative features by emphasizing critical channels.
SpatialAttention: Focuses on significant spatial regions by fusing channel-averaged and max-pooled features through a 3x3 convolution.
Embedding Module: Converts input data into patch embeddings using 2D convolution, appends a learnable classification token, and adds positional embeddings to preserve spatial order.
Transformer Components:
Intra_Patch_Attention: Models relationships within individual patches using multi-head attention, with learnable embeddings guiding feature extraction.
Inter_Patch_Attention: Captures dependencies between different patches via self-attention, enabling global context modeling.
Attention and Encoder: Stack multiple attention layers (combining intra- and inter-patch mechanisms) with feed-forward networks (MLP) to form the Transformer encoder, facilitating deep feature refinement.
TEDNet Integration: Combines initial CNN feature extraction, channel/spatial attention, and Transformer encoding, followed by fully connected layers for final classification (4 output classes).
2. Training and Evaluation Code
This script implements the training, validation, and result analysis pipeline for the TEDNet model, focusing on end-to-end experimentation with EEG data:
Data Preparation:
Loads training and testing data from CSV files, splitting them into feature matrices (train_data, test_data) and label vectors (train_labels, test_labels).
Converts data to PyTorch tensors and reshapes them into 4D format (samples × channels × height × width) to match the model's input requirements.
Uses TensorDataset and DataLoader for batching, shuffling, and efficient data loading (batch size = 64).
Training Configuration:
Sets hyperparameters: learning rate (0.0001), number of epochs (500), and device (GPU if available, else CPU).
Initializes the TEDNet model, Adam optimizer (with weight decay for regularization), and cross-entropy loss function.
Training Loop:
The train() function performs forward passes, loss calculation, backpropagation, and parameter updates, returning training accuracy.
The tst() function evaluates the model on test data, computing metrics such as loss, accuracy, recall, precision, F1-score, and Cohen's kappa score (averaged over batches).
Model Saving and Metrics Tracking:
Saves the model checkpoint with the highest test accuracy during training.
Tracks metrics across epochs and multiple runs (10 iterations), storing results in lists for subsequent analysis.
Result Analysis:
Computes mean and standard deviation of metrics across runs.
Exports detailed results (loss, accuracy, recall, etc.) to an Excel file (TEDNet.xlsx) for further visualization and reporting.
Key Notes
The model is designed to handle structured data (e.g., EEG signals) by combining local feature extraction (CNN, intra-patch attention) and global context modeling (Transformer, inter-patch attention).
The training pipeline ensures robust evaluation through repeated runs, metric averaging, and comprehensive result logging, facilitating reproducibility and performance analysis.
