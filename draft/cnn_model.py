import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from tqdm import tqdm


class FullSupervisedCNN(nn.Module):
    """
    Supervised baseline:
    - même encoder que SimCLRModel (ResNet18 adapté CIFAR)
    - même classification_head que SimCLRClassification
    """

    def __init__(self, input_shape=(1, 3, 32, 32), hidden_dims=(512, 256), n_classes=100):
        super().__init__()

        # -----------------------------
        # 1) ENCODER = ResNet18 façon SimCLR
        # -----------------------------
        backbone = models.resnet18(weights=None)

        # Adaptation CIFAR (32x32)
        backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        backbone.maxpool = nn.Identity()

        in_fc_dim = backbone.fc.in_features  # normalement 512
        backbone.fc = nn.Identity()

        self.encoder = backbone

        # -----------------------------
        # 2) HEAD = même pattern que SimCLRClassification
        # dims = [latent_dim, *hidden_dims, n_classes]
        # -----------------------------
        latent_dim = in_fc_dim
        dims = [latent_dim, *hidden_dims, n_classes]
        linear_layers = [nn.Linear(dims[0], dims[1])]
        for i in range(1, len(dims) - 1):
            linear_layers.append(nn.ReLU())
            linear_layers.append(nn.Linear(dims[i], dims[i + 1]))

        self.classification_head = nn.Sequential(*linear_layers)

    # ------------ FREEZE / UNFREEZE ------------
    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True
        self.encoder.train()

    # ------------ FORWARD ------------
    def forward(self, x):
        h = self.encoder(x)               # (B, 512)
        logits = self.classification_head(h)  # (B, n_classes)
        return logits

    # ------------ HELPER TOP-1 / TOP-5 ------------
    @staticmethod
    def _top1_top5_correct(logits, y, k=5):
        """
        Retourne (nb_correct_top1, nb_correct_topk) pour un batch.
        """
        # top-1
        preds = logits.argmax(dim=1)
        correct_top1 = (preds == y).float().sum().item()

        # top-k
        _, topk = logits.topk(k, dim=1)
        correct_topk = (topk == y.unsqueeze(1)).any(dim=1).float().sum().item()

        return correct_top1, correct_topk

    # ------------ TRAIN + VALID ------------
    def train_and_validate(
        self,
        train_loader,
        valid_loader,
        epochs,
        optimizer,
        device,
        verbose=True,
        patience=10,
        min_delta=0.0,
    ):
        """
        history:
        - train_loss, valid_loss
        - train_score, valid_score  = top-5 accuracy (pour compatibilité plots)
        + (en interne, on log aussi top-1)
        """
        history = {
            "train_loss": [],
            "valid_loss": [],
            "train_score": [],   # top-5
            "valid_score": [],   # top-5
        }

        criterion = nn.CrossEntropyLoss()
        self.to(device)

        best_valid_loss = float("inf")
        best_state_dict = None
        patience_counter = 0

        for epoch in range(epochs):
            # ---------- TRAIN ----------
            self.train()
            train_loss = 0.0
            train_top1 = 0
            train_top5 = 0
            n_train = 0

            for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
                X, y = X.to(device), y.to(device)

                optimizer.zero_grad()
                logits = self(X)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                batch_size = X.size(0)
                train_loss += loss.item() * batch_size
                n_train += batch_size

                # top-1 & top-5
                batch_top1, batch_top5 = self._top1_top5_correct(logits, y, k=5)
                train_top1 += batch_top1
                train_top5 += batch_top5

            train_loss /= n_train
            train_top1_acc = train_top1 / n_train
            train_top5_acc = train_top5 / n_train

            # ---------- VALID ----------
            self.eval()
            valid_loss = 0.0
            valid_top1 = 0
            valid_top5 = 0
            n_valid = 0

            with torch.no_grad():
                for X, y in valid_loader:
                    X, y = X.to(device), y.to(device)
                    logits = self(X)
                    loss = criterion(logits, y)

                    batch_size = X.size(0)
                    valid_loss += loss.item() * batch_size
                    n_valid += batch_size

                    batch_top1, batch_top5 = self._top1_top5_correct(logits, y, k=5)
                    valid_top1 += batch_top1
                    valid_top5 += batch_top5

            valid_loss /= n_valid
            valid_top1_acc = valid_top1 / n_valid
            valid_top5_acc = valid_top5 / n_valid

            # on garde top-5 dans history["*_score"] pour les plots existants
            history["train_loss"].append(train_loss)
            history["valid_loss"].append(valid_loss)
            history["train_score"].append(train_top5_acc)
            history["valid_score"].append(valid_top5_acc)

            if verbose:
                print(
                    f"[Epoch {epoch+1}/{epochs}] "
                    f"train_loss={train_loss:.4f} valid_loss={valid_loss:.4f} "
                    f"train_top1={train_top1_acc:.4f} train_top5={train_top5_acc:.4f} "
                    f"valid_top1={valid_top1_acc:.4f} valid_top5={valid_top5_acc:.4f}"
                )

            # ealry stopping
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
