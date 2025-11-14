import requests
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import copy

SERVER_URL = "http://192.168.1.2:5000"

# ----------- Model -----------
class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)

    def forward(self, x):
        return self.fc(x)

model = SimpleNN()

# ----------- Get weights from server -----------
print("Fetching global model...")
res = requests.get(f"{SERVER_URL}/get_weights")
weights_json = res.json()

# load weights
state_dict = {k: torch.tensor(v) for k, v in weights_json.items()}
model.load_state_dict(state_dict)

print("Loaded global weights.")

# ----------- Local training -----------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.view(-1))  # flatten 28x28 → 784
])

train_data = datasets.MNIST(root=".", train=True, transform=transform, download=True)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

optimizer = optim.SGD(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

print("Training locally...")

for epoch in range(1):
    for x, y in train_loader:
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()

print("Training done.")

personal_model = copy.deepcopy(model)

# ----------- Send updated weights to server -----------
updated_weights = {k: v.detach().tolist() for k, v in model.state_dict().items()}

res = requests.post(f"{SERVER_URL}/send_update",
                    json={"weights": updated_weights})

print("Server response:", res.json())
