import torch
from model.prunable_linear import PrunableLinear

def compute_sparsity_loss(model):
    sparsity_loss = 0.0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores / 0.5)
            sparsity_loss += torch.mean(torch.abs(gates))

    return sparsity_loss


def calculate_total_sparsity(model, threshold=0.05):
    total = 0
    zero = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores / 0.5)
            total += gates.numel()
            zero += (gates < threshold).sum().item()

    return zero / total


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total