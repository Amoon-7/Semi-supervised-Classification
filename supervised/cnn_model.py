# cnn_models.py
import copy
import torch
import torch.nn as nn
from torchvision import models


class FullSupervisedCNN(nn.Module):
# ResNet18 sans FC → vector 512 → Dropout → Linear(512→100)
    def __init__(self, n_classes=100):
        super().__init__()
        backbone = models.resnet18(weights=None)  

        self.encoder = nn.Sequential(*list(backbone.children())[:-1])  # (B, 512, 1, 1)
        self.feat_dim = backbone.fc.in_features  #  512

        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Linear(self.feat_dim, n_classes)

    def forward(self, x):
        feats = self.encoder(x)
        feats = feats.view(feats.size(0), -1)
        feats = self.dropout(feats)
        logits = self.classifier(feats)
        return logits

    def train_and_validate(self,train_loader,valid_loader,epochs,optimizer,device,verbose=True,patience=10,min_delta=0.0):
        history = {
            "train_loss": [],
            "valid_loss": [],
            "train_score": [],
            "valid_score": [],
        }

        criterion = nn.CrossEntropyLoss()
        self.to(device)

        best_valid_loss = float("inf")
        best_state_dict = None
        patience_counter = 0

        for epoch in range(epochs):
            #train
            self.train()
            train_loss = 0.0
            train_correct = 0
            n_train = 0

            for X, y in train_loader:
                X, y = X.to(device), y.to(device)

                optimizer.zero_grad()
                logits = self(X)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * X.size(0)
                preds = logits.argmax(dim=1)
                train_correct += (preds == y).sum().item()
                n_train += X.size(0)

            train_loss /= n_train
            train_acc = train_correct / n_train

            # validation
            self.eval()
            valid_loss = 0.0
            valid_correct = 0
            n_valid = 0

            with torch.no_grad():
                for X, y in valid_loader:
                    X, y = X.to(device), y.to(device)
                    logits = self(X)
                    loss = criterion(logits, y)

                    valid_loss += loss.item() * X.size(0)
                    preds = logits.argmax(dim=1)
                    valid_correct += (preds == y).sum().item()
                    n_valid += X.size(0)

            valid_loss /= n_valid
            valid_acc = valid_correct / n_valid

            history["train_loss"].append(train_loss)
            history["valid_loss"].append(valid_loss)
            history["train_score"].append(train_acc)
            history["valid_score"].append(valid_acc)

            if verbose:
                print(
                    f"[Epoch {epoch+1}/{epochs}] "
                    f"train_loss={train_loss:.4f} valid_loss={valid_loss:.4f} "
                    f"train_acc={train_acc:.4f} valid_acc={valid_acc:.4f}"
                )

            # early stopping
            if valid_loss + min_delta < best_valid_loss:
                best_valid_loss = valid_loss
                best_state_dict = copy.deepcopy(self.state_dict())
                patience_counter = 0
                if verbose:
                    print(f"New best valid_loss = {best_valid_loss:.4f}, saving best weights.")
            else:
                patience_counter += 1
                if verbose:
                    print(f"No improvement ({patience_counter}/{patience})")
                if patience_counter >= patience:
                    if verbose:
                        print("Early stopping triggered.")
                    break

        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)
            if verbose:
                print("Loaded best model (smallest valid_loss).")

        return history





#python -m supervised.run_cnn_supervised --params supervised/params_config/cnn_supervised.json