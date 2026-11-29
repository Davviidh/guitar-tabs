import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from notes import OPEN_STRINGS
from tab import candidates

DATA_DIR = "data/dataset"
NUM_CLASSES = 12  # frets 1..12

BASIC = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
AUGMENT = transforms.Compose([
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomAffine(degrees=2, translate=(0.02, 0.05)),
    transforms.RandomPerspective(distortion_scale=0.1, p=0.5),   # fake other camera angles
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class FretDataset(Dataset):
    def __init__(self, sessions, transform, clips=None):
        df = pd.read_csv(f"{DATA_DIR}/labels.csv")
        self.df = df[df["session"].isin(sessions)].reset_index(drop=True)
        if clips is not None:
            self.df = self.df[self.df["clip"].isin(clips)].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = Image.open(f"{DATA_DIR}/images/{row['image']}").convert("RGB")
        return self.transform(image), int(row["fret"]) - 1

def make_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)  # pretrained on ImageNet
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)           # new last layer: 512 → 12
    return model

def evaluate(model, loader, device):
    model.eval()
    exact, near, total = 0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb).argmax(dim=1)
            exact += (pred == yb).sum().item()
            near += ((pred - yb).abs() <= 1).sum().item()   # off by at most 1 fret
            total += len(yb)
    return exact / total, near / total

def candidate_accuracy(model, ds, device):
    """For notes with 2+ fretted candidates: does the CNN pick the right one?"""
    model.eval()
    loader = DataLoader(ds, batch_size=16)            # no shuffle → same order as ds.df
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.softmax(model(xb.to(device)), dim=1).cpu())
    probs = torch.cat(probs)                          # one row of 12 probabilities per image

    correct, total = 0, 0
    for i, row in ds.df.iterrows():
        s, f = int(row["string"]), int(row["fret"])
        cands = [c for c in candidates(OPEN_STRINGS[s] + f) if c[1] >= 1]
        if len(cands) < 2:
            continue                                  # only one option: nothing to decide
        best = max(cands, key=lambda c: probs[i, c[1] - 1])
        correct += best == (s, f)
        total += 1
    return correct / total, total


def train(train_sessions, test_sessions, epochs=10, train_clips=None, test_clips=None, seed=0):
    torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    train_loader = DataLoader(FretDataset(train_sessions, AUGMENT, train_clips), batch_size=16, shuffle=True)
    test_loader = DataLoader(FretDataset(test_sessions, BASIC, test_clips), batch_size=16)

    model = make_model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()                             # "learning mode"
        total_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)         # 1. how wrong?
            optimizer.zero_grad()                 # 2. clear old directions
            loss.backward()                       # 3. compute new directions
            optimizer.step()                      # 4. move the weights a bit
            total_loss += loss.item() * len(yb)
        acc, near = evaluate(model, test_loader, device)
        print(f"epoch {epoch + 1}: train loss {total_loss / len(train_loader.dataset):.3f}, test acc {acc:.2f}, within 1 fret {near:.2f}")

    acc, n = candidate_accuracy(model, test_loader.dataset, device)
    print(f"candidate accuracy: {acc:.2f} on {n} images")
    torch.save(model.state_dict(), "models/fret_cnn.pt")
    return acc

if __name__ == "__main__":
    for train_sets in (["s02"], ["s02", "yt1"]):
        scores = [train(train_sets, ["s01"], seed=s) for s in range(3)]
        print(train_sets, [round(x, 2) for x in scores], "mean", round(sum(scores) / 3, 2))