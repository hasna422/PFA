# metrics.py
import os
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

def calculate_additional_metrics(predicted, target):
    predicted_flat = predicted.view(-1).cpu().numpy().astype(bool)
    target_flat = target.view(-1).cpu().numpy().astype(bool)
    precision = precision_score(target_flat, predicted_flat, average='binary', zero_division=0)
    recall = recall_score(target_flat, predicted_flat, average='binary', zero_division=0)
    f1 = f1_score(target_flat, predicted_flat, average='binary', zero_division=0)
    return precision, recall, f1

def iou(predicted, target):
    predicted, target = predicted.bool(), target.bool()
    intersection = (predicted & target).float().sum()
    union = (predicted | target).float().sum()
    return (intersection / union).item() if union > 0 else 1.0

def dice_coefficient(predicted, target):
    predicted, target = predicted.bool(), target.bool()
    intersection = (predicted & target).float().sum()
    total = predicted.float().sum() + target.float().sum()
    return (2.0 * intersection / total).item() if total > 0 else 1.0

import os
import matplotlib.pyplot as plt

def save_metrics_graph(metrics_dict, save_dir="graphes", best_epoch=None):
    """
    Sauvegarde les courbes train/val des métriques dans le dossier `graphes/`.

    metrics_dict : dict
        Exemple :
        {
            "dice_coeff": [...],
            "val_dice_coeff": [...],
            "iou": [...],
            "val_iou": [...]
        }
    best_epoch : int (optionnel), indique l'epoch du meilleur modèle
    """
    os.makedirs(save_dir, exist_ok=True)

    # Boucler uniquement sur les métriques "train" et chercher leur équivalent "val_"
    for metric_name, train_values in metrics_dict.items():
        if metric_name.startswith("val_"):
            continue  # on ne prend que les métriques train

        val_key = f"val_{metric_name}"
        if val_key not in metrics_dict:
            continue  # si pas de métrique validation correspondante, on passe

        val_values = metrics_dict[val_key]

        # Création de la figure
        plt.figure()
        epochs = range(1, len(train_values) + 1)

        plt.plot(epochs, train_values, label=f'Train {metric_name}', color="tomato")
        plt.plot(epochs, val_values, label=f'Val {metric_name}', color="royalblue")

        # Best epoch
        if best_epoch is not None and best_epoch < len(val_values):
            plt.scatter(best_epoch + 1, val_values[best_epoch],
                        color="red", marker="x", s=100, label="Best Model")

        plt.xlabel("Epoch")
        plt.ylabel(metric_name.upper())
        plt.title(f"Courbe {metric_name}")
        plt.legend()
        plt.grid(True)

        # Sauvegarde
        plt.savefig(os.path.join(save_dir, f"{metric_name}_curve.png"))
        plt.close()


def save_learning_curves(train_loss, val_loss, save_dir="graphes"):
    """
    Sauvegarde la courbe d'apprentissage loss train/val
    """
    os.makedirs(save_dir, exist_ok=True)
    plt.figure()
    plt.plot(range(1, len(train_loss)+1), train_loss, label='Train Loss')
    plt.plot(range(1, len(val_loss)+1), val_loss, label='Validation Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Courbes d'apprentissage")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "learning_curve.png"))
    plt.close()

def save_prediction_samples(model, dataloader, device, save_dir="graphes/predictions", num_samples=3):
    """
    Sauvegarde des images originales, masques réels et masques prédits côte à côte.
    """
    import numpy as np
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for i, (images, masks) in enumerate(dataloader):
            if i >= num_samples:
                break
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            preds = torch.sigmoid(outputs) > 0.5

            # On prend la première image du batch
            img = images[0].permute(1, 2, 0).cpu().numpy()
            # Normalisation (si nécessaire)
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            mask_true = masks[0].squeeze().cpu().numpy()
            mask_pred = preds[0].squeeze().cpu().numpy()

            fig, axs = plt.subplots(1, 3, figsize=(12, 4))
            axs[0].imshow(img)
            axs[0].set_title("Image originale")
            axs[1].imshow(mask_true, cmap="gray")
            axs[1].set_title("Masque réel")
            axs[2].imshow(mask_pred, cmap="gray")
            axs[2].set_title("Masque prédit")

            for ax in axs:
                ax.axis("off")

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"sample_{i+1}.png"))
            plt.close()


