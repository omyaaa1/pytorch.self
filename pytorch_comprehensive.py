"""
COMPREHENSIVE PYTORCH PROJECT
Demonstrates all major PyTorch concepts, keywords, and operations
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Dataset
import numpy as np
import matplotlib.pyplot as plt

print("=" * 80)
print("COMPREHENSIVE PYTORCH TUTORIAL - ALL KEYWORDS AND CONCEPTS")
print("=" * 80)

# ============================================================================
# 1. TENSORS - The fundamental data structure in PyTorch
# ============================================================================
print("\n" + "=" * 80)
print("1. TENSORS - Creating and manipulating tensors")
print("=" * 80)

# Creating tensors in different ways
print("\n--- Creating Tensors ---")
# From Python list
t1 = torch.tensor([1, 2, 3, 4, 5])
print(f"tensor from list: {t1}")

# Using torch functions
t2 = torch.zeros(3, 4)
print(f"zeros tensor shape (3,4):\n{t2}")

t3 = torch.ones(2, 3)
print(f"ones tensor shape (2,3):\n{t3}")

t4 = torch.rand(2, 3)  # Random values between 0 and 1
print(f"random tensor shape (2,3):\n{t4}")

t5 = torch.randn(2, 3)  # Random normal distribution
print(f"random normal tensor:\n{t5}")

t6 = torch.arange(0, 10, 2)  # Similar to range
print(f"arange tensor: {t6}")

t7 = torch.linspace(0, 1, 5)  # Linear space
print(f"linspace tensor: {t7}")

# Tensor properties
print("\n--- Tensor Properties ---")
tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(f"shape: {tensor.shape}")
print(f"size: {tensor.size()}")
print(f"dtype: {tensor.dtype}")
print(f"device: {tensor.device}")
print(f"requires_grad: {tensor.requires_grad}")
print(f"ndim: {tensor.ndim}")
print(f"numel (total elements): {tensor.numel()}")

# ============================================================================
# 2. TENSOR OPERATIONS
# ============================================================================
print("\n" + "=" * 80)
print("2. TENSOR OPERATIONS")
print("=" * 80)

print("\n--- Arithmetic Operations ---")
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print(f"a + b = {a + b}")
print(f"a - b = {a - b}")
print(f"a * b = {a * b}")  # Element-wise multiplication
print(f"a / b = {a / b}")
print(f"a ** 2 = {a ** 2}")
print(f"torch.sqrt(a) = {torch.sqrt(a)}")
print(f"torch.exp(a) = {torch.exp(a)}")
print(f"torch.log(a) = {torch.log(a)}")

print("\n--- Matrix Operations ---")
m1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
m2 = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

print(f"Matrix multiplication (matmul):\n{torch.matmul(m1, m2)}")
print(f"Or using @:\n{m1 @ m2}")
print(f"Transpose:\n{m1.T}")
print(f"Determinant: {torch.det(m1)}")

print("\n--- Reduction Operations ---")
tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(f"sum: {torch.sum(tensor)}")
print(f"sum along dim 0: {torch.sum(tensor, dim=0)}")
print(f"sum along dim 1: {torch.sum(tensor, dim=1)}")
print(f"mean: {torch.mean(tensor)}")
print(f"std: {torch.std(tensor)}")
print(f"max: {torch.max(tensor)}")
print(f"min: {torch.min(tensor)}")

print("\n--- Indexing and Slicing ---")
tensor = torch.arange(24).reshape(2, 3, 4)
print(f"Original tensor shape: {tensor.shape}")
print(f"tensor[0]: {tensor[0]}")
print(f"tensor[:, 1]: {tensor[:, 1]}")
print(f"tensor[0, 1, 2]: {tensor[0, 1, 2]}")

print("\n--- Shape Manipulation ---")
tensor = torch.arange(12)
print(f"Original: {tensor.shape}")
print(f"view(3, 4): {tensor.view(3, 4).shape}")
print(f"reshape(2, 6): {tensor.reshape(2, 6).shape}")
print(f"flatten: {tensor.reshape(-1).shape}")

t1 = torch.tensor([[1, 2], [3, 4]])
t2 = torch.tensor([[5, 6], [7, 8]])
print(f"cat along dim 0: {torch.cat([t1, t2], dim=0).shape}")
print(f"stack: {torch.stack([t1, t2]).shape}")

print("\n--- Cloning and Detaching ---")
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x.clone()  # Create a copy
z = x.detach()  # Remove from computation graph
print(f"Original requires_grad: {x.requires_grad}")
print(f"Cloned requires_grad: {y.requires_grad}")
print(f"Detached requires_grad: {z.requires_grad}")

# ============================================================================
# 3. AUTOGRAD - Automatic Differentiation
# ============================================================================
print("\n" + "=" * 80)
print("3. AUTOGRAD - Automatic Differentiation & Backpropagation")
print("=" * 80)

print("\n--- Computing Gradients ---")
x = torch.tensor([2.0, 3.0], requires_grad=True)
y = x ** 2
z = y.sum()

print(f"x: {x}")
print(f"y = x^2: {y}")
print(f"z = sum(y): {z}")

z.backward()  # Backpropagation
print(f"x.grad (dz/dx): {x.grad}")
# Expected: [4.0, 6.0] because d(x^2)/dx = 2x

print("\n--- More Complex Autograd ---")
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = torch.tensor([4.0, 5.0, 6.0], requires_grad=True)

z = torch.sum(x * y)
z.backward()

print(f"x.grad: {x.grad}")
print(f"y.grad: {y.grad}")

print("\n--- Gradient Accumulation ---")
x = torch.tensor([1.0, 2.0], requires_grad=True)

# First computation
y = (x ** 2).sum()
y.backward()
print(f"After first backward, x.grad: {x.grad}")

# Second computation (gradients accumulate by default)
z = (x ** 3).sum()
z.backward()
print(f"After second backward, x.grad: {x.grad}")

# Clear gradients
x.grad.zero_()
print(f"After zero_(), x.grad: {x.grad}")

print("\n--- no_grad() Context ---")
x = torch.tensor([1.0, 2.0], requires_grad=True)

with torch.no_grad():
    y = x ** 2
    print(f"Inside no_grad, y.requires_grad: {y.requires_grad}")

# ============================================================================
# 4. NEURAL NETWORK BASICS
# ============================================================================
print("\n" + "=" * 80)
print("4. NEURAL NETWORK BASICS")
print("=" * 80)

print("\n--- Simple Linear Layer ---")
linear = nn.Linear(3, 2)  # Input size 3, output size 2
print(f"Weight shape: {linear.weight.shape}")
print(f"Bias shape: {linear.bias.shape}")

x = torch.randn(4, 3)  # Batch size 4, input size 3
output = linear(x)
print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")

print("\n--- Activation Functions ---")
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

print(f"x: {x}")
print(f"ReLU: {F.relu(x)}")
print(f"Sigmoid: {torch.sigmoid(x)}")
print(f"Tanh: {torch.tanh(x)}")
print(f"Softmax: {F.softmax(x.unsqueeze(0), dim=1)}")
print(f"Log Softmax: {F.log_softmax(x.unsqueeze(0), dim=1)}")
print(f"LeakyReLU: {F.leaky_relu(x)}")
print(f"ELU: {F.elu(x)}")

print("\n--- Building a Custom Neural Network ---")

class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 2)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = SimpleNet()
x = torch.randn(5, 10)  # Batch of 5, input size 10
output = model(x)
print(f"Model output shape: {output.shape}")

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params}")
print(f"Trainable parameters: {trainable_params}")

# ============================================================================
# 5. LOSS FUNCTIONS
# ============================================================================
print("\n" + "=" * 80)
print("5. LOSS FUNCTIONS")
print("=" * 80)

print("\n--- Regression Loss Functions ---")
output = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
target = torch.tensor([[1.2, 2.1], [2.9, 4.2]])

mse_loss = nn.MSELoss()
print(f"MSE Loss: {mse_loss(output, target).item():.4f}")

mae_loss = nn.L1Loss()
print(f"MAE Loss: {mae_loss(output, target).item():.4f}")

smooth_l1 = nn.SmoothL1Loss()
print(f"Smooth L1 Loss: {smooth_l1(output, target).item():.4f}")

print("\n--- Classification Loss Functions ---")
output = torch.randn(4, 3)  # Batch size 4, 3 classes
target = torch.tensor([0, 1, 2, 1])

ce_loss = nn.CrossEntropyLoss()
print(f"CrossEntropyLoss: {ce_loss(output, target).item():.4f}")

bce_loss = nn.BCEWithLogitsLoss()
binary_output = torch.randn(4, 1)
binary_target = torch.randint(0, 2, (4, 1)).float()
print(f"BCEWithLogitsLoss: {bce_loss(binary_output, binary_target).item():.4f}")

# ============================================================================
# 6. OPTIMIZERS
# ============================================================================
print("\n" + "=" * 80)
print("6. OPTIMIZERS")
print("=" * 80)

print("\n--- Common Optimizers ---")
model = SimpleNet()

# SGD
sgd = optim.SGD(model.parameters(), lr=0.01)
print(f"SGD optimizer created")

# Adam
adam = optim.Adam(model.parameters(), lr=0.001)
print(f"Adam optimizer created")

# RMSprop
rmsprop = optim.RMSprop(model.parameters(), lr=0.01)
print(f"RMSprop optimizer created")

# Adagrad
adagrad = optim.Adagrad(model.parameters(), lr=0.01)
print(f"Adagrad optimizer created")

# Using optimizer
print("\n--- Using Optimizer in Training ---")
model = SimpleNet()
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

x = torch.randn(8, 10)
y = torch.randint(0, 2, (8,))

# Forward pass
output = model(x)
loss = loss_fn(output, y)
print(f"Loss: {loss.item():.4f}")

# Backward pass
optimizer.zero_grad()  # Clear old gradients
loss.backward()        # Compute gradients
optimizer.step()       # Update weights
print(f"Optimizer step completed")

# ============================================================================
# 7. DATA LOADING
# ============================================================================
print("\n" + "=" * 80)
print("7. DATA LOADING & DATASETS")
print("=" * 80)

print("\n--- Creating Datasets ---")
# Create sample data
X = torch.randn(100, 10)
y = torch.randint(0, 2, (100,))

# Create TensorDataset
dataset = TensorDataset(X, y)
print(f"Dataset length: {len(dataset)}")
print(f"First sample: {dataset[0]}")

# DataLoader
dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
print(f"Number of batches: {len(dataloader)}")

print("\n--- Iterating through DataLoader ---")
for i, (batch_x, batch_y) in enumerate(dataloader):
    print(f"Batch {i}: X shape {batch_x.shape}, y shape {batch_y.shape}")
    if i == 2:  # Show first 3 batches
        break

print("\n--- Custom Dataset ---")
class CustomDataset(Dataset):
    def __init__(self, size=100):
        self.size = size
        self.data = torch.randn(size, 5)
        self.labels = torch.randint(0, 2, (size,))
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

custom_dataset = CustomDataset(100)
custom_loader = DataLoader(custom_dataset, batch_size=16, shuffle=True)
print(f"Custom dataset created with {len(custom_dataset)} samples")

# ============================================================================
# 8. TRAINING LOOP - COMPLETE EXAMPLE
# ============================================================================
print("\n" + "=" * 80)
print("8. COMPLETE TRAINING LOOP EXAMPLE")
print("=" * 80)

# Create simple dataset
X_train = torch.randn(200, 10)
y_train = torch.randint(0, 2, (200,))
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Create model
model = SimpleNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\nTraining for 5 epochs...")
epochs = 5

for epoch in range(epochs):
    total_loss = 0.0
    num_batches = 0
    
    for batch_x, batch_y in train_loader:
        # Forward pass
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    avg_loss = total_loss / num_batches
    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

# ============================================================================
# 9. COMMON NEURAL NETWORK LAYERS
# ============================================================================
print("\n" + "=" * 80)
print("9. COMMON NEURAL NETWORK LAYERS")
print("=" * 80)

print("\n--- Dense Layers ---")
linear = nn.Linear(10, 5)
x = torch.randn(2, 10)
print(f"Linear: {linear(x).shape}")

print("\n--- Convolutional Layers ---")
conv1d = nn.Conv1d(3, 16, kernel_size=3)
x_conv = torch.randn(2, 3, 20)
print(f"Conv1d output: {conv1d(x_conv).shape}")

conv2d = nn.Conv2d(3, 16, kernel_size=3)
x_img = torch.randn(2, 3, 32, 32)
print(f"Conv2d output: {conv2d(x_img).shape}")

print("\n--- Pooling Layers ---")
max_pool = nn.MaxPool2d(kernel_size=2)
avg_pool = nn.AvgPool2d(kernel_size=2)
x_pool = torch.randn(2, 3, 32, 32)
print(f"MaxPool2d output: {max_pool(x_pool).shape}")
print(f"AvgPool2d output: {avg_pool(x_pool).shape}")

print("\n--- Normalization Layers ---")
batch_norm = nn.BatchNorm1d(10)
layer_norm = nn.LayerNorm(10)
x_norm = torch.randn(2, 10)
print(f"BatchNorm1d output: {batch_norm(x_norm).shape}")
print(f"LayerNorm output: {layer_norm(x_norm).shape}")

print("\n--- Dropout ---")
dropout = nn.Dropout(p=0.5)
x_drop = torch.randn(2, 10)
print(f"Dropout output: {dropout(x_drop).shape}")

print("\n--- Embedding Layer ---")
embedding = nn.Embedding(num_embeddings=100, embedding_dim=10)
indices = torch.tensor([1, 5, 10])
print(f"Embedding output shape: {embedding(indices).shape}")

print("\n--- Recurrent Layers ---")
rnn = nn.RNN(input_size=10, hidden_size=20, num_layers=2)
x_rnn = torch.randn(5, 2, 10)  # (seq_len, batch_size, input_size)
output, hidden = rnn(x_rnn)
print(f"RNN output shape: {output.shape}, hidden shape: {hidden.shape}")

lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2)
output_lstm, (hidden, cell) = lstm(x_rnn)
print(f"LSTM output shape: {output_lstm.shape}, hidden shape: {hidden.shape}")

gru = nn.GRU(input_size=10, hidden_size=20, num_layers=2)
output_gru, hidden_gru = gru(x_rnn)
print(f"GRU output shape: {output_gru.shape}, hidden shape: {hidden_gru.shape}")

# ============================================================================
# 10. REGULARIZATION TECHNIQUES
# ============================================================================
print("\n" + "=" * 80)
print("10. REGULARIZATION TECHNIQUES")
print("=" * 80)

print("\n--- L1 and L2 Regularization ---")
model = SimpleNet()
optimizer = optim.SGD(model.parameters(), lr=0.01, weight_decay=0.0001)  # L2
print("L2 regularization added via weight_decay")

print("\n--- Early Stopping Pattern ---")
best_loss = float('inf')
patience = 3
patience_counter = 0
# In real training, check validation loss each epoch
print("Early stopping implemented by monitoring validation loss")

print("\n--- Learning Rate Scheduling ---")
model = SimpleNet()
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
print("Learning rate scheduler created")

# Other schedulers
scheduler_exp = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
print("ExponentialLR and CosineAnnealingLR schedulers available")

# ============================================================================
# 11. MODEL SAVING AND LOADING
# ============================================================================
print("\n" + "=" * 80)
print("11. MODEL SAVING AND LOADING")
print("=" * 80)

model = SimpleNet()
model_path = "pytorch_model.pth"

# Save model state
torch.save(model.state_dict(), model_path)
print(f"Model saved to {model_path}")

# Load model state
new_model = SimpleNet()
new_model.load_state_dict(torch.load(model_path))
print(f"Model loaded from {model_path}")

# Save entire model
torch.save(model, "pytorch_model_full.pth")
print("Full model saved")

loaded_model = torch.load("pytorch_model_full.pth")
print("Full model loaded")

# Save checkpoint
checkpoint = {
    'epoch': 5,
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'loss': 0.123
}
torch.save(checkpoint, "checkpoint.pth")
print("Checkpoint saved")

# ============================================================================
# 12. GPU/DEVICE HANDLING
# ============================================================================
print("\n" + "=" * 80)
print("12. GPU/DEVICE HANDLING")
print("=" * 80)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Move tensors to device
x = torch.randn(3, 3)
x = x.to(device)
print(f"Tensor on device: {x.device}")

# Move model to device
model = SimpleNet().to(device)
print("Model moved to device")

# ============================================================================
# 13. TENSOR DTYPES
# ============================================================================
print("\n" + "=" * 80)
print("13. TENSOR DATA TYPES")
print("=" * 80)

print("\n--- Different Data Types ---")
t_float32 = torch.tensor([1.0, 2.0], dtype=torch.float32)
t_float64 = torch.tensor([1.0, 2.0], dtype=torch.float64)
t_int32 = torch.tensor([1, 2], dtype=torch.int32)
t_int64 = torch.tensor([1, 2], dtype=torch.int64)
t_bool = torch.tensor([True, False], dtype=torch.bool)

print(f"float32: {t_float32.dtype}")
print(f"float64: {t_float64.dtype}")
print(f"int32: {t_int32.dtype}")
print(f"int64: {t_int64.dtype}")
print(f"bool: {t_bool.dtype}")

print("\n--- Type Conversion ---")
t = torch.tensor([1.0, 2.0])
print(f"Original dtype: {t.dtype}")
print(f"As int: {t.int().dtype}")
print(f"As float64: {t.double().dtype}")

# ============================================================================
# 14. ADVANCED TENSOR OPERATIONS
# ============================================================================
print("\n" + "=" * 80)
print("14. ADVANCED TENSOR OPERATIONS")
print("=" * 80)

print("\n--- Broadcasting ---")
a = torch.randn(3, 1)
b = torch.randn(1, 4)
c = a + b
print(f"a shape: {a.shape}, b shape: {b.shape}, result: {c.shape}")

print("\n--- Gathering and Scattering ---")
x = torch.tensor([[1, 2], [3, 4]])
indices = torch.tensor([[0, 0], [1, 0]])
print(f"Gather result: {torch.gather(x, 1, indices)}")

print("\n--- einsum (Einstein Summation) ---")
a = torch.randn(3, 4)
b = torch.randn(4, 5)
c = torch.einsum('ij,jk->ik', a, b)
print(f"einsum matrix mult result shape: {c.shape}")

print("\n--- Advanced Indexing ---")
x = torch.arange(24).reshape(2, 3, 4)
print(f"Original shape: {x.shape}")
print(f"Advanced indexing [0, [0, 2], :]: {x[0, [0, 2], :].shape}")

# ============================================================================
# 15. USEFUL UTILITIES
# ============================================================================
print("\n" + "=" * 80)
print("15. USEFUL UTILITIES")
print("=" * 80)

print("\n--- Setting Seeds ---")
torch.manual_seed(42)
np.random.seed(42)
print("Seeds set for reproducibility")

print("\n--- Printing Model Architecture ---")
model = SimpleNet()
print(model)

print("\n--- Frozen Parameters ---")
model = SimpleNet()
for param in model.fc1.parameters():
    param.requires_grad = False
print("First layer frozen (requires_grad = False)")

print("\n--- Gradient Checking ---")
x = torch.randn(5, 10, requires_grad=True)
model = SimpleNet()
output = model(x)
loss = output.sum()
loss.backward()
print(f"Gradients computed: {x.grad is not None}")

print("\n--- Memory Management ---")
torch.cuda.empty_cache()
print("GPU cache cleared (if CUDA available)")

# ============================================================================
# 16. BATCH PROCESSING AND VECTORIZATION
# ============================================================================
print("\n" + "=" * 80)
print("16. BATCH PROCESSING")
print("=" * 80)

print("\n--- Processing Batches ---")
model = SimpleNet()
batch_size = 32
num_samples = 1000

# Create dummy data
X = torch.randn(num_samples, 10)

# Process in batches
for i in range(0, num_samples, batch_size):
    batch_X = X[i:i+batch_size]
    with torch.no_grad():
        predictions = model(batch_X)
    print(f"Batch {i//batch_size}: input shape {batch_X.shape}, output shape {predictions.shape}")
    if i >= 2 * batch_size:
        break

# ============================================================================
# 17. PRECISION AND CASTING
# ============================================================================
print("\n" + "=" * 80)
print("17. PRECISION AND CASTING")
print("=" * 80)

print("\n--- Mixed Precision ---")
model = SimpleNet()
scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
print("GradScaler ready for mixed precision training")

print("\n--- Type Casting ---")
x = torch.randn(3, 3)
print(f"Original: {x.dtype}")
print(f"Half precision: {x.half().dtype}")
print(f"Float: {x.float().dtype}")
print(f"Double: {x.double().dtype}")

print("\n" + "=" * 80)
print("PYTORCH COMPREHENSIVE TUTORIAL COMPLETED!")
print("=" * 80)
print("\nKey Takeaways:")
print("- Tensors are the core data structure")
print("- Autograd handles automatic differentiation")
print("- nn module provides pre-built layers and models")
print("- optim contains various optimizers")
print("- DataLoader helps manage batch processing")
print("- Always use proper device handling (CPU/GPU)")
print("- Save/load models for reproducibility")
