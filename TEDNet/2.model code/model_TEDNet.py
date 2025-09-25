# Import open-source numerical computing library, used for storing and processing large matrices
import numpy as np
# Import function from scikit-learn for splitting dataset into training and testing sets
from sklearn.model_selection import train_test_split
# Import PyTorch core library for building deep learning models
import torch
# Import PyTorch's neural network module, containing basic neural network layers
import torch.nn as nn
# Import PyTorch's functional module, containing activation functions, loss functions, etc.
import torch.nn.functional as F
# Import PyTorch's optimization module, containing optimization algorithms (e.g., Adam, SGD)
import torch.optim as optim
# Import PyTorch's data handling module, for dataset and data loader operations
import torch.utils.data as Data
# Import matplotlib's plotting module, used for data visualization
import matplotlib.pyplot as plt
# Import scikit-learn's preprocessing module, for data preprocessing (e.g., normalization, standardization)
from sklearn import preprocessing
# Import DataLoader (for batch processing) and TensorDataset (for wrapping tensors into dataset) from PyTorch
from torch.utils.data import DataLoader, TensorDataset
# Import pandas library, used for data manipulation and analysis (e.g., reading CSV files)
import pandas as pd
# Import hinge loss function from scikit-learn, used for model evaluation
from sklearn.metrics import hinge_loss
# Import ml_collections, used for managing model configuration parameters
import ml_collections
# Import common neural network layers and loss functions from PyTorch's neural network module
from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm, MSELoss
# Import copy module, used for deep copying objects (e.g., neural network layers)
import copy
# Import math module, used for mathematical operations (e.g., square root)
import math
# Import warnings module, used for handling warning messages
import warnings


def config():
    """Define relevant hyperparameters and configuration settings for the model"""
    config = ml_collections.ConfigDict()  # Create a configuration dictionary to store parameters
    config.position_embeddings = 257  # Dimension of position embeddings
    config.img_size_x = 21  # X-dimension size when splitting the image into small patches (adjustable hyperparameter)
    config.img_size_y = 1  # Y-dimension size when splitting the image into small patches (adjustable hyperparameter)
    config.patches_size_x = 21  # X-dimension size of each small image patch (adjustable hyperparameter)
    config.patches_size_y = 1  # Y-dimension size of each small image patch (adjustable hyperparameter)
    config.hidden_size = 640  # Hidden layer dimension; must be divisible by the number of attention heads
    config.transformer = ml_collections.ConfigDict()  # Sub-configuration for Transformer-related parameters
    config.transformer.mlp_dim = 320  # Number of neurons in the fully connected layer of Transformer's MLP (adjustable hyperparameter)
    config.transformer.num_heads = 16  # Number of heads in multi-head attention (adjustable hyperparameter)
    config.transformer.num_layers = 2  # Number of layers in Transformer Encoder (adjustable hyperparameter)
    config.transformer.attention_dropout_rate = 0  # Dropout rate for attention weights
    config.transformer.dropout_rate = 0.1  # General dropout rate in Transformer
    config.classifier = 'token'  # Type of classifier (uses a dedicated classification token here)
    config.representation_size = None  # Size of intermediate representation (not used here)
    return config


class ChannelAttention(nn.Module):
    """Channel Attention Module: Focus on important channels by learning channel-wise attention weights"""

    def __init__(self, in_planes, ratio=5):
        super(ChannelAttention, self).__init__()
        # Adaptive average pooling: compress spatial dimensions to 1x1 while keeping channel dimension unchanged
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # Adaptive max pooling: same spatial compression as average pooling, captures different feature information
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 1x1 convolution layer: reduce channel dimension (downsampling)
        self.fc1 = nn.Conv2d(in_planes, in_planes // 5, 1, bias=False)
        # ReLU activation function: introduce non-linearity
        self.relu1 = nn.ReLU()
        # 1x1 convolution layer: restore channel dimension (upsampling)
        self.fc2 = nn.Conv2d(in_planes // 5, in_planes, 1, bias=False)

        # Sigmoid activation function: map attention weights to [0, 1] range
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Calculate average-pooled features -> downsample channels -> activate -> upsample channels
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        # Calculate max-pooled features -> downsample channels -> activate -> upsample channels
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        # Combine average-pooled and max-pooled attention weights
        out = avg_out + max_out
        # Normalize weights to [0, 1] and return
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """Spatial Attention Module: Focus on important spatial regions by learning spatial-wise attention weights"""

    def __init__(self):
        super(SpatialAttention, self).__init__()
        # 3x3 convolution layer: fuse channel-wise average/max features to generate spatial attention map
        self.con1 = nn.Conv2d(2, 1, 3, padding=1, bias=False)
        # Sigmoid activation function: map spatial attention weights to [0, 1] range
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Compute average value across channel dimension (keep spatial dimensions)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        # Compute max value across channel dimension (keep spatial dimensions)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # Concatenate average and max features along channel dimension (2 input channels for convolution)
        x = torch.cat([avg_out, max_out], dim=1)
        # Generate spatial attention map via convolution
        x = self.con1(x)
        # print(x)  # Optional: print attention map for debugging
        # Normalize spatial weights to [0, 1] and return
        return self.sigmoid(x)


class Embeddings(nn.Module):
    """Embedding Module: Convert image patches to embeddings and add position embeddings + classification token"""

    def __init__(self, config, in_channels=1):
        super(Embeddings, self).__init__()
        # Dropout layer: prevent overfitting (uses Transformer's dropout rate)
        self.dropout = Dropout((config.transformer["dropout_rate"]))
        # Position embedding parameter: learnable positional information (shape: [1, num_positions, hidden_size])
        self.position_embeddings = nn.Parameter(torch.zeros(1, config.position_embeddings, config.hidden_size))
        # Classification token parameter: dedicated token for final classification (shape: [1, 1, hidden_size])
        self.classifer_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        # Get patch size from config (x and y dimensions)
        patch_size_x = config.patches_size_x  # X-dimension of each small patch
        patch_size_y = config.patches_size_y  # Y-dimension of each small patch
        # 2D convolution layer: convert image patches to embeddings (output channel = hidden_size)
        self.patch_embeddings = Conv2d(in_channels=in_channels,
                                       out_channels=config.hidden_size,
                                       kernel_size=(patch_size_x, patch_size_y),
                                       stride=(
                                       patch_size_x, patch_size_y))  # Stride = patch size to avoid overlapping patches

    def forward(self, x):
        bs = x.shape[0]  # Get batch size (number of samples in current batch)
        # Convert input image to patch embeddings via convolution
        x = self.patch_embeddings(x)

        # Flatten spatial dimensions (3rd and 4th dimensions) into a single "patch count" dimension
        # Purpose: each patch is represented as a 1D embedding vector
        x = x.flatten(2)
        # Expand classification token to match batch size (shape: [bs, 1, hidden_size])
        cls_tokens = self.classifer_token.expand(bs, -1, -1)

        # Transpose dimensions: swap "hidden_size" (2nd) and "patch count" (3rd) -> new shape: [bs, num_patches, hidden_size]
        x = x.transpose(-1, -2)

        # Concatenate classification token with patch embeddings along "patch count" dimension
        # New shape: [bs, num_patches + 1, hidden_size] (classification token is added at the beginning)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add position embeddings to patch + classification token embeddings (inject positional information)
        embeddings = x + self.position_embeddings
        # Apply dropout to embeddings to prevent overfitting
        embeddings = self.dropout(embeddings)

        return embeddings


class Intra_Patch_Attention(nn.Module):
    """Intra-Patch Attention Module: Model dependencies within individual image patches"""

    def __init__(self, config, vis):
        super(Intra_Patch_Attention, self).__init__()
        self.vis = vis  # Flag: whether to return attention weights for visualization
        self.num_attention_heads = config.transformer["num_heads"]  # Number of multi-head attention heads
        self.att_norm = LayerNorm(config.hidden_size, eps=1e-6)  # Layer normalization for attention input

        # Calculate dimension of each attention head (hidden_size must be divisible by num_heads)
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size  # Total dimension across all heads

        # Linear layers to project input to query, key, value vectors
        self.query = Linear(config.hidden_size, self.all_head_size)
        self.key = Linear(config.hidden_size, self.all_head_size)
        self.value = Linear(config.hidden_size, self.all_head_size)
        # Linear layer to project concatenated multi-head outputs back to hidden_size
        self.out = Linear(config.hidden_size, config.hidden_size)
        # Dropout layers for attention weights and final projection
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])
        # Softmax function: normalize attention weights to sum to 1
        self.softmax = Softmax(dim=-1)

        # Check if hidden_size is divisible by num_heads (required for multi-head attention)
        if config.hidden_size % self.num_attention_heads != 0:
            raise Exception('Hidden size is not divisible by the number of attention heads')

        self.head_size = int(
            config.hidden_size // self.num_attention_heads)  # Re-define head size (same as attention_head_size)

    def transpose_for_scores(self, x):
        """Reshape input tensor to fit multi-head attention (split hidden dimension into heads)"""
        # New shape: [batch_size, sequence_length, num_heads, head_size]
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)

        # Reshape tensor to new shape
        x = x.view(*new_x_shape)

        # Transpose dimensions to [batch_size, num_heads, sequence_length, head_size]
        # Purpose: align dimensions for matrix multiplication (query @ key^T)
        return x.permute(0, 2, 1, 3)

    def forward(self, q, x):
        # Project input x to key and value vectors
        key = self.key(x)
        value = self.value(x)

        # Reshape query, key, value to multi-head format
        q = self.transpose_for_scores(q)
        key = self.transpose_for_scores(key)
        value = self.transpose_for_scores(value)

        # Calculate attention scores: query @ key^T (shape: [batch, num_heads, seq_len_q, seq_len_k])
        attention_scores = torch.matmul(q, key.transpose(-1, -2))
        # Scale scores by square root of head size to prevent large values (stabilize training)
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # Normalize scores to attention weights using softmax
        attention_probs = self.softmax(attention_scores)

        # Apply dropout to attention weights
        attention_probs = self.attn_dropout(attention_probs)
        # Calculate context vector: attention_weights @ value (weighted sum of values)
        context_layer = torch.matmul(attention_probs, value)
        # Transpose back to [batch, seq_len, num_heads, head_size] and make contiguous (for memory alignment)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        # Reshape to [batch, seq_len, all_head_size] (concatenate all heads)
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        # Project context vector back to hidden_size and apply dropout
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        # Return attention weights if visualization is enabled, else return None
        weights = attention_probs if self.vis else None

        return attention_output, weights


class Inter_Patch_Attention(nn.Module):
    """Inter-Patch Attention Module: Model dependencies between different image patches"""

    def __init__(self, config, vis):
        super(Inter_Patch_Attention, self).__init__()
        self.vis = vis  # Flag: whether to return attention weights for visualization
        self.num_attention_heads = config.transformer["num_heads"]  # Number of multi-head attention heads

        # Calculate dimension of each attention head (hidden_size must be divisible by num_heads)
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size  # Total dimension across all heads

        # Linear layers to project input to query, key, value vectors
        self.query = Linear(config.hidden_size, self.all_head_size)
        self.key = Linear(config.hidden_size, self.all_head_size)
        self.value = Linear(config.hidden_size, self.all_head_size)
        # Linear layer to project concatenated multi-head outputs back to hidden_size
        self.out = Linear(config.hidden_size, config.hidden_size)
        # Dropout layers for attention weights and final projection
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])
        # Softmax function: normalize attention weights to sum to 1
        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        """Reshape input tensor to fit multi-head attention (split hidden dimension into heads)"""
        # New shape: [batch_size, sequence_length, num_heads, head_size]
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)

        # Reshape tensor to new shape
        x = x.view(*new_x_shape)

        # Transpose dimensions to [batch_size, num_heads, sequence_length, head_size]
        # Purpose: align dimensions for matrix multiplication (query @ key^T)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        # hidden_states shape: (batch_size, num_patches + 1, hidden_size)
        # Project hidden states to query, key, value vectors (single-head format initially)
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        # Reshape query, key, value to multi-head format
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # Calculate attention scores: query @ key^T (shape: [batch, num_heads, seq_len, seq_len])
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        # Scale scores by square root of head size to prevent large values (stabilize training)
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # Normalize scores to attention weights using softmax
        attention_probs = self.softmax(attention_scores)
        # Apply dropout to attention weights
        attention_probs = self.attn_dropout(attention_probs)

        # Calculate context vector: attention_weights @ value (weighted sum of values)
        context_layer = torch.matmul(attention_probs, value_layer)
        # Transpose back to [batch, seq_len, num_heads, head_size] and make contiguous
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        # Reshape to [batch, seq_len, all_head_size] (concatenate all heads)
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        # Project context vector back to hidden_size, apply ReLU activation, and project again
        attention_output = self.out(context_layer)
        attention_output = torch.relu(attention_output)
        attention_output = self.out(attention_output)
        # Apply dropout to final projection output
        attention_output = self.proj_dropout(attention_output)
        # Return attention weights if visualization is enabled, else return None
        weights = attention_probs if self.vis else None

        return attention_output, weights  # Output shape: (batch_size, num_patches + 1, hidden_size), attention weights (optional)


class Attention(nn.Module):
    """Integrated Attention Module: Combine Intra-Patch Attention, Inter-Patch Attention, and Feed-Forward Network (FFN)"""

    def __init__(self, config, vis):
        super(Attention, self).__init__()
        self.config = config  # Model configuration parameters
        self.vis = vis  # Flag: whether to return attention weights for visualization
        self.patch_nums = config.position_embeddings  # Number of image patches
        self.patch_size = config.patches_size_x * config.patches_size_y  # Total pixels per patch
        self.hidden_size = config.hidden_size  # Hidden layer dimension
        self.mlp_dim = config.transformer.mlp_dim  # Number of neurons in FFN

        self.num_attention_heads = config.transformer["num_heads"]  # Number of multi-head attention heads

        ## Intra-Patch Attention related components
        # Learnable embedding parameters for intra-patch attention (one per patch)
        self.intra_embeddings = nn.Parameter(torch.rand(self.patch_nums, 1, 1, self.num_attention_heads),
                                             requires_grad=True)
        # List of linear layers to generate intra-patch embeddings (one linear layer per patch)
        self.embeddings_generator = nn.ModuleList(
            [nn.Sequential(*[nn.Linear(self.num_attention_heads, self.hidden_size)]) for _ in range(self.patch_nums)])
        # Instantiate Intra-Patch Attention module
        self.intra_patch_attention = Intra_Patch_Attention(self.config, self.vis)

        ## Inter-Patch Attention related component
        # Instantiate Inter-Patch Attention module
        self.inter_patch_attention = Inter_Patch_Attention(self.config, self.vis)

        # Layer normalization for attention input and FFN input
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        # Instantiate FFN module
        self.ffn = Mlp(config)

    def forward(self, x):
        batch_size = x.size(0)  # Get batch size
        intra_out_concat = None  # Initialize variable to store concatenated intra-patch attention outputs

        h = x  # Residual connection: store original input for later addition
        x = self.attention_norm(x)  # Apply layer normalization to attention input

        #### Intra-Patch Attention Calculation ####
        for i in range(self.patch_nums):
            # Extract the i-th patch's embedding from the input (shape: [batch_size, 1, hidden_size])
            t = x[:, i: i + 1, :]
            # print(np.shape(x))  # Optional: print input shape for debugging
            # print(np.shape(t))  # Optional: print single patch shape for debugging

            # Generate intra-patch embedding for the i-th patch and expand to match batch size
            intra_emb = self.embeddings_generator[i](self.intra_embeddings[i]).expand(batch_size, -1, -1)
            """
            Concatenation purpose: Explicitly integrate intra-patch embedding information into the input sequence.
            Suitable for scenarios where features from different sources need to be combined for processing.

            Alternative (no concatenation): Directly model relationships between intra_emb and t via attention,
            maintaining the independence of the input sequence. Suitable for scenarios emphasizing the relationship
            between intra_emb and t rather than merging them into a single entity.

            This setup uses attention to learn how to extract important features from data by combining 
            known data (patches) with trainable query vectors. Particularly useful for tasks requiring 
            local detail modeling (e.g., image processing).
            """
            # Concatenate intra-patch embedding with the i-th patch embedding (shape: [batch_size, 2, hidden_size])
            t = torch.cat([intra_emb, t], dim=1)
            # print(np.shape(intra_emb))  # Optional: print intra-embedding shape for debugging
            # print(np.shape(t))  # Optional: print concatenated shape for debugging
            # print(111111111111)  # Optional: debug marker

            # Compute intra-patch attention output (use intra_emb as query, concatenated t as key/value)
            out, attention = self.intra_patch_attention(intra_emb, t)

            # Concatenate intra-patch outputs across all patches
            if intra_out_concat == None:
                intra_out_concat = out  # Initialize with first patch's output
            else:
                intra_out_concat = torch.cat([intra_out_concat, out], dim=1)  # Append subsequent patches' outputs

        # print(np.shape(intra_out_concat))  # Optional: print concatenated intra-patch output shape for debugging

        #### Inter-Patch Attention Calculation ####
        # Compute inter-patch attention output (model relationships between all patches)
        inter_out, inter_attention = self.inter_patch_attention(x)

        # Residual connection: add original input, intra-patch output, and inter-patch output
        out = h + intra_out_concat + inter_out
        # out = h + inter_out  # Optional: disable intra-patch attention (for ablation studies)
        h = out  # Update residual connection value for FFN

        ## Feed-Forward Network (FFN) Calculation ##
        out = self.ffn_norm(out)  # Apply layer normalization to FFN input
        # Residual connection: add FFN output to previous residual value
        out = self.ffn(out) + h
        return out, inter_attention  # Return FFN output and inter-patch attention weights (optional)


class Mlp(nn.Module):
    """Multi-Layer Perceptron (FFN) Module: Used in Transformer layers for feature transformation"""

    def __init__(self, config):
        super(Mlp, self).__init__()
        # First linear layer: project input from hidden_size to mlp_dim (upsampling)
        self.fc1 = Linear(config.hidden_size, config.transformer["mlp_dim"])
        # Second linear layer: project input from mlp_dim back to hidden_size (downsampling)
        self.fc2 = Linear(config.transformer["mlp_dim"], config.hidden_size)
        # GELU activation function: smooth non-linearity (better performance than ReLU in Transformers)
        self.act_fn = torch.nn.functional.gelu
        # Dropout layer: prevent overfitting (uses Transformer's dropout rate)
        self.dropout = Dropout(config.transformer["dropout_rate"])

        self._init_weights()  # Initialize weights for linear layers

    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization and biases with small normal distribution"""
        nn.init.xavier_uniform_(
            self.fc1.weight)  # Xavier uniform for fc1 weights (avoids vanishing/exploding gradients)
        nn.init.xavier_uniform_(self.fc2.weight)  # Xavier uniform for fc2 weights
        nn.init.normal_(self.fc1.bias, std=1e-6)  # Small normal distribution for fc1 biases
        nn.init.normal_(self.fc2.bias, std=1e-6)  # Small normal distribution for fc2 biases

    def forward(self, x):
        # First linear layer -> activation -> dropout
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        # Second linear layer -> dropout
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Encoder(nn.Module):
    """Transformer Encoder Module: Stack multiple Attention layers (with FFN) for deep feature extraction"""

    def __init__(self, config, vis):
        super(Encoder, self).__init__()
        self.vis = vis  # Flag: whether to collect attention weights for visualization
        self.layer = nn.ModuleList()  # List to store multiple Attention layers
        # Final layer normalization for Encoder output
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        # Create and add specified number of Attention layers to the module list
        for _ in range(config.transformer["num_layers"]):
            layer = Attention(config, vis)
            self.layer.append(copy.deepcopy(layer))  # Deep copy to avoid shared parameters between layers

    def forward(self, hidden_states):
        attn_weights = []  # List to store attention weights (for visualization)
        # Pass input through each Attention layer in sequence
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            # Collect attention weights if visualization is enabled
            if self.vis:
                attn_weights.append(weights)
        # Apply final layer normalization to Encoder output
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights  # Return Encoder output and attention weights (optional)


class Transformer(nn.Module):
    """Transformer Model: Combine Embedding Module and Encoder Module"""

    def __init__(self, config, vis):
        super(Transformer, self).__init__()
        # Instantiate Embedding Module (patch + position + classification token embeddings)
        self.embeddings = Embeddings(config)
        # Instantiate Encoder Module (stacked Attention layers)
        self.encoder = Encoder(config, vis)

    def forward(self, input_ids):
        # Step 1: Convert input images to embeddings (add position and classification token)
        embedding_output = self.embeddings(input_ids)
        # Step 2: Pass embeddings through Encoder for deep feature extraction
        encoded, attn_weights = self.encoder(embedding_output)
        return encoded, attn_weights  # Return Encoder output and attention weights (optional)


class TEDNet(nn.Module):
    """TEDNet Model: Integrated model combining CNN, Attention (Channel/Spatial), and Transformer for classification"""

    def __init__(self):
        super(TEDNet, self).__init__()
        configs = config()  # Get model configuration parameters from config() function

        # 2D convolution layer: extract low-level spatial features (input: 1 channel, output: 8 channels)
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)
        # Instantiate Transformer model (using configs, disable attention weight visualization)
        self.transformer = Transformer(configs, False)
        # First fully connected layer: project Transformer output to 320 dimensions
        self.linear1 = Linear(640, 320)  # Fully connected layer for intermediate feature transformation
        # Second fully connected layer: project to 4 dimensions (final classification output, 4 classes)
        self.linear2 = Linear(320, 4)  # Fully connected layer for final classification
        # Instantiate Spatial Attention Module (SAM)
        self.SAM = SpatialAttention()
        # Instantiate Channel Attention Module (CAM)
        self.CAM = ChannelAttention(8)  # Input channels = 8 (output of conv1)

    def forward(self, x):
        # Step 1: Extract low-level features via convolution
        out = self.conv1(x)
        # Step 2: Apply Channel Attention (CAM) to weight important channels
        out = x * self.CAM(out)
        # Step 3: Apply Spatial Attention (SAM) to weight important spatial regions
        out = x * self.SAM(out)
        # Step 4: Average pooling across channel dimension (reduce to 1 channel for Transformer input)
        out = torch.mean(out, dim=1, keepdim=True)
        # Step 5: Pass processed features through Transformer (get patch embeddings + position encoding)
        out, attn_weights = self.transformer(out)  # Output shape: [batch, num_patches + 1, hidden_size]

        # print(np.shape(out))  # Optional: print Transformer output shape for debugging
        # Extract classification token (first element in sequence dimension) and flatten
        out = out[:, 0].view(out[:, 0].size(0), -1)

        # print(np.shape(out))  # Optional: print shape after extracting classification token for debugging
        # Step 6: Pass through first fully connected layer
        out = self.linear1(out)  # Linear transformation of classification token features
        # Step 7: Pass through second fully connected layer (final classification output)
        out = self.linear2(out)  # Map to 4-dimensional output (one per class)
        return out  # Return final classification logits