import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

# ==============================
# CONFIGURATION
# ==============================
DATA_DIR = "soil_dataset/Train"
VAL_DIR = "soil_dataset/Test"
BATCH_SIZE = 16
EPOCHS = 25
LR = 1e-4
MODEL_PATH = "efficientnet_soil_1.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

writer = SummaryWriter("runs/soil_training")

# ==============================
# TRANSFORMS (sans augmentation)
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform)

class_names = train_dataset.classes
num_classes = len(class_names)

# ==============================
# WEIGHTED SAMPLER
# ==============================
class_counts = np.bincount(train_dataset.targets)
class_weights = 1.0 / class_counts
sample_weights = class_weights[train_dataset.targets]

sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==============================
# MODEL EfficientNet
# ==============================
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

# Geler toutes les features
for param in model.features.parameters():
    param.requires_grad = False

# Débloquer les DERNIÈRES couches profondes
for param in model.features[-2:].parameters():
    param.requires_grad = True

model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model = model.to(DEVICE)

# ==============================
# LOSS / OPTIM / SCHEDULER
# ==============================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    patience=3,
    factor=0.3
)

# ==============================
# TRAIN
# ==============================
def train_one_epoch():
    model.train()
    running_loss, correct, total = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / len(train_loader), correct / total


# ==============================
# VALIDATION
# ==============================
def validate():
    model.eval()
    running_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            preds = outputs.argmax(1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    f1 = f1_score(all_labels, all_preds, average="weighted")
    return running_loss / len(val_loader), correct / total, f1, all_labels, all_preds


# ==============================
# MAIN TRAIN LOOP
# ==============================
def main():
    best_f1 = 0
    patience = 6
    counter = 0

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    start_time = time.time()

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch()
        val_loss, val_acc, val_f1, y_true, y_pred = validate()

        scheduler.step(val_f1)

        # TensorBoard logs
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        writer.add_scalar("F1/Val", val_f1, epoch)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            counter = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print("Best model saved")
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping")
                break

    print(f"\nTraining time: {round(time.time() - start_time, 2)} sec")

    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:\n", cm)

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Courbes
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.savefig("loss_curve.png")

    plt.figure()
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.legend()
    plt.title("Accuracy Curve")
    plt.savefig("accuracy_curve.png")

    print("\nCourbes sauvegardées.")
    writer.close()


if __name__ == "__main__":
    main()
