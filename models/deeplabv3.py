import torchvision.models.segmentation as seg
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
from torchvision.models import ResNet50_Weights

def get_deeplabv3(num_classes=1, backbone='resnet50', pretrained=False):
    """
    Retourne un modèle DeepLabV3 avec backbone ResNet50.
    
    Arguments :
    - num_classes : nombre de classes de sortie (1 pour binaire)
    - backbone : nom du backbone (seulement 'resnet50' supporté ici)
    - pretrained : True pour charger les poids pré-entraînés sur COCO/ResNet50
    
    Retour :
    - modèle DeepLabV3
    """
    if pretrained:
        # Charger seulement les poids du backbone pour éviter conflit num_classes
        weights_backbone = ResNet50_Weights.DEFAULT
        model = seg.deeplabv3_resnet50(
            weights=None,  # pas de poids pour la tête
            weights_backbone=weights_backbone,
            num_classes=num_classes
        )
    else:
        model = seg.deeplabv3_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes
        )
    return model
