# import torch
# from torch.utils.data import DataLoader
# import os, json

# from models.unet import UNet
# from models.unetpp import UNetPP
# from models.segnet import SegNet
# from models.deeplabv3 import DeepLabV3
# from utils.dataset import MoNuSegDataset
# from utils.metrics import (
#     dice_coefficient, iou, calculate_additional_metrics,
#     save_metrics_graph, save_prediction_samples
# )
# from utils.feature_extractor import FeatureExtractor

# # =======================
# # CONFIG
# # =======================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# batch_size = 4

# # =======================
# # LOAD VALIDATION DATA
# # =======================
# val_image_paths = json.load(open("val_images.json"))
# val_mask_dir = 'data/val/mask'
# val_annotation_paths = [p.replace("tissue_images", "annotations").replace(".tif", ".xml") for p in val_image_paths]

# val_dataset = MoNuSegDataset(val_image_paths, val_mask_dir, val_annotation_paths, augmentation=None)
# val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# # =======================
# # MODELS
# # =======================
# models = {
#     "UNet": UNet(n_channels=3, n_classes=1),
#     "UNet++": UNetPP(n_channels=3, n_classes=1),
#     "SegNet": SegNet(n_channels=3, n_classes=1),
#     "DeepLabv3": DeepLabV3(n_channels=3, n_classes=1)
# }

# feature_hooks = {
#     "UNet": ["c4.conv2", "c5.conv2", "c9.conv2"],
#     "UNet++": ["c4_3.conv2", "c5_3.conv2", "c9.conv2"],
#     "SegNet": ["encoder4", "encoder5", "decoder5"],
#     "DeepLabv3": ["layer3", "layer4", "classifier"]
# }

# # =======================
# # EVALUATION & FEATURE EXTRACTION
# # =======================
# for model_name, model in models.items():
#     print(f"\n🔹 Evaluation for {model_name} ...")
#     model_path = f"trained_models/trained_{model_name}.pth"
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.to(device)
#     model.eval()

#     total_dice = total_iou = 0.0
#     total_prec = total_rec = total_f1 = 0.0

#     # Feature extractor
#     layers_to_hook = feature_hooks.get(model_name, [])
#     feature_extractor = FeatureExtractor(model, layers_to_hook)

#     with torch.no_grad():
#         for batch_idx, (images, masks) in enumerate(val_loader):
#             images, masks = images.to(device), masks.to(device)
#             outputs = model(images)
#             preds = torch.sigmoid(outputs) > 0.5

#             total_dice += dice_coefficient(preds, masks)
#             total_iou += iou(preds, masks)
#             prec, rec, f1 = calculate_additional_metrics(preds, masks)
#             total_prec += prec
#             total_rec += rec
#             total_f1 += f1

#             # Sauvegarde des features
#             feature_extractor.save_features(batch_idx)

#     n_batches = len(val_loader)
#     results = {
#         "Dice": total_dice / n_batches,
#         "IoU": total_iou / n_batches,
#         "Precision": total_prec / n_batches,
#         "Recall": total_rec / n_batches,
#         "F1": total_f1 / n_batches
#     }

#     print(f"\n📊 Results for {model_name}:")
#     for k, v in results.items():
#         print(f"{k}: {v:.4f}")

#     # Sauvegarde des métriques et prédictions
#     save_metrics_graph({k: [v] for k, v in results.items()}, save_dir=f"graphes/{model_name}")
#     save_prediction_samples(model, val_loader, device, save_dir=f"graphes/{model_name}/predictions_val", num_samples=5)

import torch

if torch.cuda.is_available():
    print("✅ GPU détecté :", torch.cuda.get_device_name(0))
else:
    print("⚠️ Pas de GPU détecté, utilisation du CPU")
