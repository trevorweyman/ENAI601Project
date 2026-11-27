
import os
import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# 1. DICE LOSS
# ============================================================

class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation.

    Measures overlap between predicted masks and
    ground-truth masks.
    """

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.view(
            probabilities.size(0), -1
        )

        targets = targets.view(
            targets.size(0), -1
        )

        intersection = (probabilities * targets).sum(dim=1)

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
            + self.smooth
        )

        return 1.0 - dice.mean()


# ============================================================
# 2. COMBINED LOSS
# ============================================================

class CombinedLoss(nn.Module):
    """
    Combined Binary Cross-Entropy and Dice loss.

    Total Loss = alpha * BCE + beta * Dice Loss
    """

    def __init__(self, alpha=0.5, beta=0.5):

        super().__init__()

        self.alpha = alpha
        self.beta = beta

        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()

    def forward(self, logits, targets):

        bce = self.bce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)

        total_loss = (
            self.alpha * bce +
            self.beta * dice
        )

        return total_loss



def calculate_dice_score(logits, targets, threshold=0.5):
    """
    Calculate hard Dice score using thresholded predictions.
    """

    probabilities = torch.sigmoid(logits)

    predictions = (probabilities >= threshold).float()

    predictions = predictions.view(
        predictions.size(0), -1
    )

    targets = targets.view(
        targets.size(0), -1
    )

    intersection = (predictions * targets).sum(dim=1)

    dice = (
        2.0 * intersection + 1e-6
    ) / (
        predictions.sum(dim=1)
        + targets.sum(dim=1)
        + 1e-6
    )

    return dice.mean().item()


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device
):
    """
    Train the model for one epoch.
    """

    model.train()

    total_batches = len(train_loader)

    running_loss = 0.0
    running_dice = 0.0

    for batch_idx, batch in enumerate(train_loader):

        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        # Reset gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        logits = model(images)

        # Calculate loss
        loss = criterion(logits, masks)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Calculate Dice metric
        dice = calculate_dice_score(logits, masks)

        running_loss += loss.item()
        running_dice += dice

        # Print progress every 10 batches
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:

            print(
                f"Batch [{batch_idx + 1}/{total_batches}] "
                f"| Loss: {loss.item():.4f} "
                f"| Dice: {dice:.4f}",
                flush=True
            )
        

    epoch_loss = running_loss / total_batches
    epoch_dice = running_dice / total_batches

    return epoch_loss, epoch_dice


def validate_one_epoch(
    model,
    val_loader,
    criterion,
    device
):
    """
    Evaluate the model on the validation dataset.
    """

    model.eval()

    running_loss = 0.0
    running_dice = 0.0

    with torch.no_grad():

        for batch in val_loader:

            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            # Forward pass
            logits = model(images)

            # Calculate loss
            loss = criterion(logits, masks)

            # Calculate Dice metric
            dice = calculate_dice_score(logits, masks)

            running_loss += loss.item()
            running_dice += dice

    epoch_loss = running_loss / len(val_loader)
    epoch_dice = running_dice / len(val_loader)

    return epoch_loss, epoch_dice


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs=50,
    learning_rate=1e-3,
    weight_decay=1e-4,
    patience=7,
    checkpoint_dir="/content/drive/MyDrive/EchoNet/checkpoints",
    resume=True
):
    """
    Complete U-Net training pipeline.

    Features:
    - Combined BCE + Dice loss
    - Adam optimizer
    - ReduceLROnPlateau scheduler
    - Early stopping
    - Best model checkpointing

    Returns:
        model: Best-performing model
        history: Training and validation metrics
    """

    os.makedirs(checkpoint_dir, exist_ok=True)

    # --------------------------------------------------------
    # Loss function
    # --------------------------------------------------------

    criterion = CombinedLoss(
        alpha=0.5,
        beta=0.5
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # --------------------------------------------------------
    # Learning rate scheduler
    # --------------------------------------------------------

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    # --------------------------------------------------------
    # Training history
    # --------------------------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
        "learning_rate": []
    }

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    best_checkpoint_path = os.path.join(
        checkpoint_dir,
        "best_unet.pth"
    )

    last_checkpoint_path = os.path.join(checkpoint_dir, "last_checkpoint.pth")

    # --------------------------------------------------------
    # Resume from last checkpoint if available
    # --------------------------------------------------------
    if resume and os.path.exists(last_checkpoint_path):
        print(f"\nResuming training from {last_checkpoint_path}...")
        checkpoint = torch.load(last_checkpoint_path, map_location=device)
        
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        start_epoch = checkpoint["epoch"]
        best_val_loss = checkpoint["best_val_loss"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        history = checkpoint["history"]
        
        print(f"Resumed at Epoch {start_epoch + 1} | Best Val Loss: {best_val_loss:.4f}")
    else:
        print("\nStarting U-Net Training from scratch")

    print("=" * 60)

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(epochs):

        print(f"\nEpoch [{epoch + 1}/{epochs}]")

        # Training
        train_loss, train_dice = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # Validation
        val_loss, val_dice = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        # Update learning rate
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # Store history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_dice"].append(train_dice)
        history["val_dice"].append(val_dice)

        history["learning_rate"].append(current_lr)

        # Print epoch results
        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        print(
            f"Train Dice: {train_dice:.4f} | "
            f"Val Dice: {val_dice:.4f}"
        )

        print(f"Learning Rate: {current_lr:.6f}")

        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "history": history
                },
                best_checkpoint_path
            )

            print("Best model checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "No validation improvement: "
                f"{epochs_without_improvement}/{patience}"
            )
        
        # ----------------------------------------------------
        # Save latest checkpoint every epoch (for resuming)
        # ----------------------------------------------------
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
            },
            last_checkpoint_path
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if epochs_without_improvement >= patience:

            print("\nEarly stopping triggered.")
            break

    # --------------------------------------------------------
    # Restore best model
    # --------------------------------------------------------

    checkpoint = torch.load(
        best_checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nTraining completed.")
    print("=" * 60)

    print("Best epoch:", checkpoint["epoch"])
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Checkpoint:", best_checkpoint_path)

    return model, history
