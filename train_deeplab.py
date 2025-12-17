import json
import os
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from copy import deepcopy
from tqdm import tqdm
import warnings
import multiprocessing

from utils.dataset import PatchMoNuSegDataset, get_train_augmentations, get_val_augmentations
from utils.feature_extractor import FeatureExtractor
from utils.metrics import dice_coefficient, iou, save_learning_curves, save_metrics_graph, save_prediction_samples
from models.deeplabv3 import get_deeplabv3

warnings.filterwarnings("ignore", category=UserWarning, message="Argument.*")

# 🚀 Optimisations CUDA
torch.backends.cudnn.benchmark = True

# =======================
# Perte combinée
# =======================
class MedicalSegLoss(nn.Module):
    def __init__(self, alpha=0.7, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = (1 - pt)**self.gamma * bce

        pred_sigmoid = torch.sigmoid(pred)
        intersection = (pred_sigmoid * target).sum(dim=(1,2,3))
        dice_loss = 1 - (2.*intersection)/(pred_sigmoid.sum(dim=(1,2,3))+target.sum(dim=(1,2,3))+1e-8)

        return self.alpha*focal_loss.mean() + (1-self.alpha)*dice_loss.mean()

# =======================
# Initialisation des poids
# =======================
def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias,0)
    elif isinstance(m, nn.GroupNorm):
        nn.init.constant_(m.weight,1)
        nn.init.constant_(m.bias,0)

# =======================
# Remplacer BatchNorm par GroupNorm
# =======================
def replace_bn_with_gn(module, num_groups=8):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            gn = nn.GroupNorm(num_groups=num_groups, num_channels=child.num_features)
            setattr(module,name,gn)
        else:
            replace_bn_with_gn(child,num_groups)
    return module

# =======================
# Main
# =======================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = torch.cuda.is_available()
    batch_size = 8 if use_cuda else 2
    num_epochs = 100
    learning_rate = 1e-4
    weight_decay = 1e-5
    patience = 10

    # =======================
    # Chemins des patchs
    # =======================
    train_image_dir = 'data/train/tissue_images'
    train_mask_dir = 'data/train/mask'
    val_image_dir   = 'data/val/tissue_images'
    val_mask_dir    = 'data/val/mask'
    test_image_dir  = 'data/test_data'
    test_mask_dir   = 'data/test/mask'

    train_image_paths = [os.path.join(train_image_dir,f) for f in os.listdir(train_image_dir) if f.endswith('.tif')]
    val_image_paths   = [os.path.join(val_image_dir,f) for f in os.listdir(val_image_dir) if f.endswith('.tif')]
    test_image_paths  = [os.path.join(test_image_dir,f) for f in os.listdir(test_image_dir) if f.endswith('.tif')]

    # =======================
    # Datasets patchés
    # =======================
    train_dataset = PatchMoNuSegDataset(train_image_paths, train_mask_dir, patch_size=256, stride=128, augmentation=get_train_augmentations())
    val_dataset   = PatchMoNuSegDataset(val_image_paths, val_mask_dir, patch_size=256, stride=128, augmentation=get_val_augmentations())
    test_dataset  = PatchMoNuSegDataset(test_image_paths, test_mask_dir, patch_size=256, stride=128, augmentation=get_val_augmentations())

    # DataLoaders optimisés
    num_workers = min(8, os.cpu_count())
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers if use_cuda else 0,
                              pin_memory=use_cuda, persistent_workers=use_cuda)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers if use_cuda else 0,
                              pin_memory=use_cuda, persistent_workers=use_cuda)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers if use_cuda else 0,
                              pin_memory=use_cuda, persistent_workers=use_cuda)

    # =======================
    # Modèle DeepLabv3
    # =======================
    model = get_deeplabv3(num_classes=1, backbone="resnet50", pretrained=False)
    model = replace_bn_with_gn(model)
    model.apply(init_weights)
    model.to(device)

    criterion = MedicalSegLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate*10, steps_per_epoch=len(train_loader),
        epochs=num_epochs, pct_start=0.3, anneal_strategy='cos'
    )

    # AMP (activé seulement si GPU dispo)
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None

    # =======================
    # Feature hooks
    # =======================
    feature_hooks = ["backbone.layer1","backbone.layer2","backbone.layer3","backbone.layer4"]
    feature_extractor = FeatureExtractor(model, feature_hooks, save_dir="extracted_features/DeepLabv3")

    best_val_dice = 0.0
    epochs_no_improve = 0
    best_model_wts = deepcopy(model.state_dict())
    history = {'train_loss':[],'val_loss':[],'train_dice':[],'val_dice':[],'train_iou':[],'val_iou':[]}

    # =======================
    # Boucle d'entraînement
    # =======================
    for epoch in range(num_epochs):
        model.train()
        train_loss, train_dice, train_iou = 0.0,0.0,0.0
        for images, masks in train_loader:
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            optimizer.zero_grad()

            if scaler:  # 🚀 GPU + AMP
                with torch.amp.autocast("cuda"):
                    outputs = model(images)["out"]
                    loss = criterion(outputs, masks)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:  # 🖥️ CPU classique
                outputs = model(images)["out"]
                loss = criterion(outputs, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()

            with torch.no_grad():
                preds = (torch.sigmoid(outputs) > 0.5)
                train_dice += dice_coefficient(preds, masks)
                train_iou  += iou(preds, masks)
                train_loss += loss.item()

        train_loss /= len(train_loader)
        train_dice /= len(train_loader)
        train_iou  /= len(train_loader)

        # Validation
        model.eval()
        val_loss, val_dice, val_iou = 0.0,0.0,0.0
        with torch.no_grad():
            if scaler:
                with torch.amp.autocast("cuda"):
                    for images, masks in val_loader:
                        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
                        outputs = model(images)["out"]
                        loss = criterion(outputs, masks)
                        preds = (torch.sigmoid(outputs) > 0.5)
                        val_loss += loss.item()
                        val_dice += dice_coefficient(preds, masks)
                        val_iou  += iou(preds, masks)
            else:
                for images, masks in val_loader:
                    images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
                    outputs = model(images)["out"]
                    loss = criterion(outputs, masks)
                    preds = (torch.sigmoid(outputs) > 0.5)
                    val_loss += loss.item()
                    val_dice += dice_coefficient(preds, masks)
                    val_iou  += iou(preds, masks)

        val_loss /= len(val_loader)
        val_dice /= len(val_loader)
        val_iou  /= len(val_loader)

        print(f"Epoch {epoch+1}/{num_epochs} | Train Dice: {train_dice:.4f} | Val Dice: {val_dice:.4f}")

        # Early stopping
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_model_wts = deepcopy(model.state_dict())
            torch.save(model.state_dict(), "trained_models/best_DeepLabv3.pth")
            epochs_no_improve = 0
        else:
            epochs_no_improve +=1
            if epochs_no_improve>=patience:
                print("⚠️ Early stopping déclenché !")
                torch.cuda.empty_cache()
                break

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_dice'].append(train_dice)
        history['val_dice'].append(val_dice)
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)

    # Restaurer meilleur modèle
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), "trained_models/final_DeepLabv3.pth")

    # Sauvegarde métriques et prédictions
    save_learning_curves(history['train_loss'], history['val_loss'], save_dir="graphes/DeepLabv3")
    save_metrics_graph({"Dice":[history['train_dice'],history['val_dice']], "IoU":[history['train_iou'],history['val_iou']]}, save_dir="graphes/DeepLabv3")
    save_prediction_samples(model, val_loader, device, save_dir="graphes/DeepLabv3/predictions_val", num_samples=10, is_deeplab=True)
    save_prediction_samples(model, test_loader, device, save_dir="graphes/DeepLabv3/predictions_test", num_samples=10, is_deeplab=True)

    # Extraction features
    model.eval()
    for loader, split in zip([train_loader, val_loader, test_loader], ["train","val","test"]):
        os.makedirs(f"extracted_features/DeepLabv3/{split}", exist_ok=True)
        with torch.no_grad():
            for i, (images, _) in enumerate(loader):
                if i>5: break
                images = images.to(device, non_blocking=True)
                _ = model(images)["out"]
                feature_extractor.save_features(i)

    print("✅ Entraînement et extraction de features terminé !")

    # Sauvegarde historique
    with open("history_deeplabv3.json", "w") as f:
        json.dump(history, f)

if __name__=="__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()
