# from sklearn.model_selection import train_test_split
# import torch
# import torch.optim as optim
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import DataLoader
# import os, json
# import albumentations as A
# from copy import deepcopy
# import numpy as np
# from tqdm import tqdm
# import multiprocessing
# import warnings

# # Ignorer les warnings spécifiques d'Albumentations
# warnings.filterwarnings("ignore", category=UserWarning, message="Argument.*")

# # Importez vos modules personnalisés ici
# from models.unet import UNet
# from models.unetpp import NestedUNet
# from models.segnet import SegNet
# from utils.dataset import MoNuSegDataset
# from utils.metrics import (
#     iou, dice_coefficient, calculate_additional_metrics,
#     save_learning_curves, save_metrics_graph, save_prediction_samples
# )
# from utils.feature_extractor import FeatureExtractor

# # =======================
# # FONCTION DE PERTE COMBINÉE MÉDICALE
# # =======================
# class MedicalSegLoss(nn.Module):
#     """Combinaison de Dice Loss et Focal Loss pour la segmentation médicale"""
#     def __init__(self, alpha=0.7, gamma=2.0):
#         super().__init__()
#         self.alpha = alpha
#         self.gamma = gamma
        
#     def forward(self, pred, target):
#         # Focal Loss pour les classes déséquilibrées
#         bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
#         pt = torch.exp(-bce)
#         focal_loss = (1 - pt)**self.gamma * bce
        
#         # Dice Loss pour la segmentation précise
#         pred_sigmoid = torch.sigmoid(pred)
#         intersection = (pred_sigmoid * target).sum(dim=(1,2,3))
#         dice_loss = 1 - (2. * intersection) / (pred_sigmoid.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + 1e-8)
        
#         return self.alpha * focal_loss.mean() + (1 - self.alpha) * dice_loss.mean()

# # =======================
# # AUGMENTATIONS SPÉCIFIQUES AU DOMAINE MÉDICAL
# # =======================
# def get_medical_augmentations():
#     """Transformations optimisées pour les images de tissus biologiques"""
#     return A.Compose([
#         A.Resize(256, 256),
#         A.HorizontalFlip(p=0.5),
#         A.VerticalFlip(p=0.5),
#         A.RandomRotate90(p=0.5),
#         # Transformation élastique avec paramètres compatibles
#         A.ElasticTransform(alpha=120, sigma=120*0.05, p=0.5),
#         # GridDistortion avec paramètres compatibles
#         A.GridDistortion(p=0.3),
#         A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
#         A.CLAHE(p=0.3),
#         # CoarseDropout avec paramètres compatibles
#         A.CoarseDropout(p=0.5),
#         A.RandomGamma(gamma_limit=(80, 120), p=0.3),
#         # GaussNoise avec paramètres compatibles
#         A.GaussNoise(p=0.2)
#     ])

# def get_validation_transform():
#     """Transformations minimales pour la validation"""
#     return A.Compose([
#         A.Resize(256, 256)
#     ])

# # =======================
# # INITIALISATION DES POIDS
# # =======================
# def init_weights(m):
#     """Initialisation Kaiming pour les couches convolutionnelles"""
#     if isinstance(m, nn.Conv2d):
#         nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#         if m.bias is not None:
#             nn.init.constant_(m.bias, 0)
#     elif isinstance(m, nn.BatchNorm2d):
#         nn.init.constant_(m.weight, 1)
#         nn.init.constant_(m.bias, 0)

# def main():
#     # =======================
#     # CONFIGURATION AVANCÉE
#     # =======================
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     batch_size = 4 if torch.cuda.is_available() else 2
#     num_epochs = 100  # Augmenté pour permettre un meilleur apprentissage
#     patience = 10     # Patience accrue pour l'early stopping
#     learning_rate = 1e-4
#     weight_decay = 1e-5  # Régularisation L2

#     # Chemins des données
#     image_dir = 'data/training_data/tissue_images'
#     annotation_dir = 'data/training_data/annotations'
#     test_data_dir = 'data/test_data/'

#     print("Chargement des chemins de données...")
#     image_paths = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.tif')])
#     annotation_paths = sorted([os.path.join(annotation_dir, f.replace('.tif', '.xml')) 
#                             for f in os.listdir(image_dir) if f.endswith('.tif')])
#     test_image_paths = sorted([os.path.join(test_data_dir, f) for f in os.listdir(test_data_dir) if f.endswith('.tif')])

#     # Division train/val avec stratification si nécessaire
#     train_image_paths, val_image_paths, train_annotation_paths, val_annotation_paths = train_test_split(
#         image_paths, annotation_paths, test_size=0.2, random_state=42
#     )

#     # Création des datasets avec augmentations appropriées
#     train_aug = get_medical_augmentations()
#     val_test_aug = get_validation_transform()

#     print("Création des datasets...")
#     train_dataset = MoNuSegDataset(train_image_paths, 'data/train/mask', train_annotation_paths, train_aug)
#     val_dataset = MoNuSegDataset(val_image_paths, 'data/val/mask', val_annotation_paths, val_test_aug)
#     test_dataset = MoNuSegDataset(test_image_paths, 'data/test/mask', None, val_test_aug)

#     # Fonction pour filtrer les batchs corrompus
#     def collate_fn(batch):
#         batch = [b for b in batch if b[0] is not None and b[1] is not None]
#         return torch.utils.data.dataloader.default_collate(batch)

#     # Création des DataLoaders
#     print("Création des DataLoaders...")
#     num_workers = 0  # Désactiver le multiprocessing pour éviter les problèmes
#     pin_memory = torch.cuda.is_available()  # Activer seulement si CUDA est disponible
    
#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
#                             num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)
#     val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
#                             num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)
#     test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
#                             num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)

#     # Sauvegarde des chemins
#     print("Sauvegarde des chemins de données...")
#     for split_name, paths in zip(["train", "val", "test"], [train_image_paths, val_image_paths, test_image_paths]):
#         with open(f"{split_name}_images.json", 'w') as f:
#             json.dump(paths, f)

#     # =======================
#     # MODÈLES ET CONFIGURATION
#     # =======================
#     models = {
#         "UNet": UNet(n_channels=3, n_classes=1),
#         "UNet++": NestedUNet(num_classes=1, input_channels=3),
#         "SegNet": SegNet(in_channels=3, num_classes=1),
#     }

#     # Appliquer l'initialisation des poids
#     for model in models.values():
#         model.apply(init_weights)

#     # Feature layers hooks
#     feature_hooks = {
#     "UNet": ["c4.conv2", "c5.conv2", "c9.conv2"],
#     "UNet++":[ "conv3_1.conv2",  # Profondeur moyenne
#                 "conv4_0.conv2",  # Profondeur maximale
#                 "conv0_3.conv2"   # Raffinement final
#             ],
    
#     "SegNet": [  "enc1.2",  # caractéristiques basses (bords, textures)
#                 "enc2.2",  # caractéristiques moyennes (formes, motifs)
#                 "dec2_conv.2"  # caractéristiques plus haut niveau (près de la sortie, combinées)
#             ],
   
#     }

#     # =======================
#     # BOUCLE D'ENTRAÎNEMENT AVANCÉE
#     # =======================
#     for model_name, model in models.items():
#         print(f"\n{'='*50}")
#         print(f"🔹 ENTRAÎNEMENT DU MODÈLE: {model_name}")
#         print(f"{'='*50}")
        
#         model = model.to(device)
#         criterion = MedicalSegLoss(alpha=0.7, gamma=2.0)
#         optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        
#         # Scheduler OneCycle pour une convergence rapide
#         scheduler = optim.lr_scheduler.OneCycleLR(
#             optimizer,
#             max_lr=learning_rate * 10,
#             steps_per_epoch=len(train_loader),
#             epochs=num_epochs,
#             pct_start=0.3,
#             anneal_strategy='cos'
#         )
        
#         # Suivi des meilleurs résultats
#         best_val_dice = 0.0
#         epochs_no_improve = 0
#         best_model_wts = deepcopy(model.state_dict())
#         history = {
#             'train_loss': [], 'val_loss': [],
#             'train_dice': [], 'val_dice': [],
#             'train_iou': [], 'val_iou': []
#         }
        
#         # Barre de progression pour les epochs
#         epoch_pbar = tqdm(range(num_epochs), desc=f"Training {model_name}")
        
#         for epoch in epoch_pbar:
#             # ===== PHASE D'ENTRAÎNEMENT =====
#             model.train()
#             epoch_train_loss = 0.0
#             epoch_train_dice = 0.0
#             epoch_train_iou = 0.0
            
#             # Barre de progression pour les batches d'entraînement
#             train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Train", leave=False)
#             for images, masks in train_pbar:
#                 images, masks = images.to(device), masks.to(device)
#                 optimizer.zero_grad()
                
#                 outputs = model(images)
#                 loss = criterion(outputs, masks)
#                 loss.backward()
                
#                 # Gradient clipping pour la stabilité
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
#                 optimizer.step()
#                 scheduler.step()
                
#                 # Calcul des métriques
#                 with torch.no_grad():
#                     preds = torch.sigmoid(outputs) > 0.5
#                     dice = dice_coefficient(preds, masks)
#                     iou_val = iou(preds, masks)
                
#                 epoch_train_loss += loss.item()
#                 epoch_train_dice += dice
#                 epoch_train_iou += iou_val
                
#                 # Mise à jour de la barre de progression
#                 train_pbar.set_postfix({
#                     'loss': f"{loss.item():.4f}",
#                     'dice': f"{dice:.4f}",
#                     'lr': f"{scheduler.get_last_lr()[0]:.2e}"
#                 })
            
#             # Métriques moyennes pour l'epoch
#             n_batches = len(train_loader)
#             history['train_loss'].append(epoch_train_loss / n_batches)
#             history['train_dice'].append(epoch_train_dice / n_batches)
#             history['train_iou'].append(epoch_train_iou / n_batches)
            
#             # ===== PHASE DE VALIDATION =====
#             model.eval()
#             epoch_val_loss = 0.0
#             epoch_val_dice = 0.0
#             epoch_val_iou = 0.0
            
#             with torch.no_grad():
#                 val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Validation", leave=False)
#                 for images, masks in val_pbar:
#                     images, masks = images.to(device), masks.to(device)
#                     outputs = model(images)
#                     loss = criterion(outputs, masks)
                    
#                     preds = torch.sigmoid(outputs) > 0.5
#                     dice = dice_coefficient(preds, masks)
#                     iou_val = iou(preds, masks)
                    
#                     epoch_val_loss += loss.item()
#                     epoch_val_dice += dice
#                     epoch_val_iou += iou_val
                    
#                     val_pbar.set_postfix({
#                         'val_loss': f"{loss.item():.4f}",
#                         'val_dice': f"{dice:.4f}"
#                     })
            
#             # Métriques moyennes pour la validation
#             n_val_batches = len(val_loader)
#             history['val_loss'].append(epoch_val_loss / n_val_batches)
#             history['val_dice'].append(epoch_val_dice / n_val_batches)
#             history['val_iou'].append(epoch_val_iou / n_val_batches)
            
#             # Mise à jour de la barre de progression principale
#             epoch_pbar.set_postfix({
#                 'train_loss': f"{history['train_loss'][-1]:.4f}",
#                 'val_loss': f"{history['val_loss'][-1]:.4f}",
#                 'train_dice': f"{history['train_dice'][-1]:.4f}",
#                 'val_dice': f"{history['val_dice'][-1]:.4f}",
#                 'lr': f"{scheduler.get_last_lr()[0]:.2e}"
#             })
            
#             # Early stopping et sauvegarde du meilleur modèle
#             current_val_dice = history['val_dice'][-1]
#             if current_val_dice > best_val_dice:
#                 best_val_dice = current_val_dice
#                 epochs_no_improve = 0
#                 best_model_wts = deepcopy(model.state_dict())
#                 torch.save(model.state_dict(), f"trained_models/best_{model_name}.pth")
#                 print(f"\n✅ Nouveau meilleur modèle {model_name} - Dice: {best_val_dice:.4f}")
#             else:
#                 epochs_no_improve += 1
#                 if epochs_no_improve >= patience:
#                     print(f"\n⚠️ Early stopping déclenché à l'epoch {epoch+1}")
#                     break
        
#         # ===== FIN D'ENTRAÎNEMENT POUR CE MODÈLE =====
#         # Restaurer et sauvegarder le meilleur modèle
#         model.load_state_dict(best_model_wts)
#         torch.save(model.state_dict(), f"trained_models/final_{model_name}.pth")
        
#         # Sauvegarde des courbes d'apprentissage
#         save_learning_curves(history['train_loss'], history['val_loss'], save_dir=f"graphes/{model_name}")
#         save_metrics_graph({
#             "Dice": [history['train_dice'], history['val_dice']],
#             "IoU": [history['train_iou'], history['val_iou']]
#         }, save_dir=f"graphes/{model_name}")
        
#         # Sauvegarde des prédictions
#         save_prediction_samples(model, val_loader, device, save_dir=f"graphes/{model_name}/predictions_val", num_samples=10)
#         save_prediction_samples(model, test_loader, device, save_dir=f"graphes/{model_name}/predictions_test", num_samples=10)
        
#         # Extraction des caractéristiques (limitée à quelques batches)
#         layers_to_hook = feature_hooks.get(model_name, [])
#         if layers_to_hook:
#             print(f"Extraction des caractéristiques pour {model_name}...")
#             feature_extractor = FeatureExtractor(model, layers_to_hook)
#             with torch.no_grad():
#                 for i, (images, _) in enumerate(train_loader):
#                     if i > 5:  # Limiter à 5 batches pour économiser de l'espace
#                         break
#                     images = images.to(device)
#                     _ = model(images)
#                     feature_extractor.save_features(i)
        
#         print(f"Entraînement de {model_name} terminé avec succès!")
#         print(f"Meilleur Dice de validation: {best_val_dice:.4f}\n")

#     print("🎉 Tous les modèles ont été entraînés avec succès!")

# if __name__ == "__main__":
#     # Désactiver le mode spawn pour éviter les problèmes sous Windows
#     multiprocessing.set_start_method('spawn', force=True)
#     main()
# train_optimized.py
import os
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from copy import deepcopy
from tqdm import tqdm
import multiprocessing
import warnings

from utils.dataset import PatchMoNuSegDataset, get_train_augmentations, get_val_augmentations
from utils.feature_extractor import FeatureExtractor
from utils.metrics import dice_coefficient, iou, save_learning_curves, save_metrics_graph, save_prediction_samples
from models.unet import UNet
from models.unetpp import NestedUNet
from models.segnet import SegNet

warnings.filterwarnings("ignore", category=UserWarning, message="Argument.*")

# =======================
# PERTE COMBINÉE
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
        dice_loss = 1 - (2. * intersection) / (pred_sigmoid.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + 1e-8)

        return self.alpha * focal_loss.mean() + (1 - self.alpha) * dice_loss.mean()


# =======================
# INITIALISATION DES POIDS
# =======================
def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


# =======================
# MAIN
# =======================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 4 if torch.cuda.is_available() else 2
    num_epochs = 100
    learning_rate = 1e-4
    weight_decay = 1e-5
    patience = 10

    # =======================
    # CHEMINS DES PATCHS
    # =======================
    train_image_dir = 'data/train/tissue_images'
    train_mask_dir = 'data/train/mask'
    val_image_dir = 'data/val/tissue_images'
    val_mask_dir = 'data/val/mask'
    test_data_dir = 'data/test_data'
    test_mask_dir = 'data/test/mask'


    train_image_paths = [os.path.join(train_image_dir, f) for f in os.listdir(train_image_dir) if f.endswith('.tif')]
    val_image_paths = [os.path.join(val_image_dir, f) for f in os.listdir(val_image_dir) if f.endswith('.tif')]
    test_image_paths = [os.path.join(test_data_dir, f) for f in os.listdir(test_data_dir) if f.endswith('.tif')]

    # =======================
    # DATASETS PATCH_MoNuSeg
    # =======================
    train_dataset = PatchMoNuSegDataset(train_image_paths, train_mask_dir, patch_size=256, stride=128, augmentation=get_train_augmentations())
    val_dataset   = PatchMoNuSegDataset(val_image_paths, val_mask_dir, patch_size=256, stride=128, augmentation=get_val_augmentations())
    test_dataset  = PatchMoNuSegDataset(test_image_paths,test_mask_dir ,patch_size=256, stride=128, augmentation=get_val_augmentations())

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    # =======================
    # MODÈLES
    # =======================
    models = {
        "UNet": UNet(n_channels=3, n_classes=1),
        "UNet++": NestedUNet(num_classes=1, input_channels=3),
        "SegNet": SegNet(in_channels=3, num_classes=1)
    }
    
    #Feature layers hooks
    feature_hooks = {
        "UNet": ["c4.conv2", "c5.conv2", "c9.conv2"],
        "UNet++":[ "conv3_1.conv2",  # Profondeur moyenne
                    "conv4_0.conv2",  # Profondeur maximale
                    "conv0_3.conv2"   # Raffinement final
                ],
        
        "SegNet": [  "enc1.2",  # caractéristiques basses (bords, textures)
                    "enc2.2",  # caractéristiques moyennes (formes, motifs)
                    "dec2_conv.2"  # caractéristiques plus haut niveau (près de la sortie, combinées)
                ],
    
        }

    for model in models.values():
        model.apply(init_weights)

    # =======================
    # ENTRAÎNEMENT
    # =======================
    for model_name, model in models.items():
        print(f"\n=== ENTRAINEMENT {model_name} ===")
        model = model.to(device)
        criterion = MedicalSegLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        best_val_dice = 0.0
        epochs_no_improve = 0
        best_model_wts = deepcopy(model.state_dict())
        history = {'train_loss': [], 'val_loss': [], 'train_dice': [], 'val_dice': [], 'train_iou': [], 'val_iou': []}

        for epoch in range(num_epochs):
            # ----- TRAIN -----
            model.train()
            train_loss, train_dice, train_iou = 0, 0, 0
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()

                preds = torch.sigmoid(outputs) > 0.5
                train_dice += dice_coefficient(preds, masks)
                train_iou += iou(preds, masks)
                train_loss += loss.item()

            train_loss /= len(train_loader)
            train_dice /= len(train_loader)
            train_iou /= len(train_loader)

            # ----- VALIDATION -----
            model.eval()
            val_loss, val_dice, val_iou = 0, 0, 0
            with torch.no_grad():
                for images, masks in val_loader:
                    images, masks = images.to(device), masks.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, masks)
                    preds = torch.sigmoid(outputs) > 0.5
                    val_loss += loss.item()
                    val_dice += dice_coefficient(preds, masks)
                    val_iou += iou(preds, masks)
            val_loss /= len(val_loader)
            val_dice /= len(val_loader)
            val_iou /= len(val_loader)

            print(f"Epoch {epoch+1}/{num_epochs} | Train Dice: {train_dice:.4f} | Val Dice: {val_dice:.4f}")

            # Sauvegarde du meilleur modèle
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                best_model_wts = deepcopy(model.state_dict())
                torch.save(model.state_dict(), f"trained_models/best_{model_name}.pth")
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print("Early stopping déclenché !")
                    break

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_dice'].append(train_dice)
            history['val_dice'].append(val_dice)
            history['train_iou'].append(train_iou)
            history['val_iou'].append(val_iou)

        # Restaurer meilleur modèle
        model.load_state_dict(best_model_wts)
        torch.save(model.state_dict(), f"trained_models/final_{model_name}.pth")

        # Courbes et prédictions
        os.makedirs(f"graphes/{model_name}", exist_ok=True)
        save_learning_curves(history['train_loss'], history['val_loss'], save_dir=f"graphes/{model_name}")
        save_metrics_graph(
            {
                "dice": history["train_dice"],
                "val_dice": history["val_dice"],
                "iou": history["train_iou"],
                "val_iou": history["val_iou"]
            },
            save_dir=f"graphes/{model_name}"
        )
        save_prediction_samples(model, val_loader, device, save_dir=f"graphes/{model_name}/predictions_val", num_samples=10)
        save_prediction_samples(model, test_loader, device, save_dir=f"graphes/{model_name}/predictions_test", num_samples=10)
        
        # Extraction des caractéristiques (limitée à quelques batches)
        layers_to_hook = feature_hooks.get(model_name, [])
        if layers_to_hook:
            print(f"Extraction des caractéristiques pour {model_name}...")
            feature_extractor = FeatureExtractor(model, layers_to_hook)
            with torch.no_grad():
                for i, (images, _) in enumerate(train_loader):
                    if i > 5:  # Limiter à 5 batches pour économiser de l'espace
                        break
                    images = images.to(device)
                    _ = model(images)
                    feature_extractor.save_features(i)
        print(f"{model_name} entraîné avec succès ! Best Val Dice: {best_val_dice:.4f}\n")


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()
