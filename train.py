import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from model.network import SimplePrunableNet
from utils import compute_sparsity_loss, calculate_total_sparsity, evaluate

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

criterion = nn.CrossEntropyLoss()

lambda_values = [1e-3, 1e-2, 1e-1, 1]

for lam in lambda_values:
    print(f"\nTraining with lambda = {lam}")

    model = SimplePrunableNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(8):
        model.train()

        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            ce_loss = criterion(outputs, labels)
            sparsity_loss = compute_sparsity_loss(model)

            loss = ce_loss + lam * sparsity_loss * 100

            loss.backward()
            optimizer.step()

    acc = evaluate(model, testloader, device)
    sparsity = calculate_total_sparsity(model)

    print(f"Accuracy: {acc:.2f}%, Sparsity: {sparsity*100:.2f}%")