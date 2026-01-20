import torch
from torchvision import datasets, transforms
from models.autoencoder import AutoEncoder

transform = transforms.ToTensor()
dataset = datasets.MNIST(root='data', train=True, transform=transform, download=True)
loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

model = AutoEncoder()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = torch.nn.MSELoss()

for epoch in range(5):
    for img, _ in loader:
        output = model(img)
        loss = loss_fn(output, img)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} | Loss: {loss.item()}")
