import torch

def compare_pt_files(file1, file2, tol=1e-8):
    """
    Compare deux fichiers .pt qui contiennent des tenseurs ou des state_dict.
    Retourne True si identiques, False sinon.
    """
    data1 = torch.load(file1, map_location='cpu')
    data2 = torch.load(file2, map_location='cpu')

    # Si ce sont des tenseurs simples
    if isinstance(data1, torch.Tensor) and isinstance(data2, torch.Tensor):
        return torch.allclose(data1, data2, atol=tol)

    # Si ce sont des dictionnaires de poids
    if isinstance(data1, dict) and isinstance(data2, dict):
        keys1 = set(data1.keys())
        keys2 = set(data2.keys())
        if keys1 != keys2:
            print("❌ Les clés sont différentes !")
            return False
        for k in keys1:
            if not torch.allclose(data1[k], data2[k], atol=tol):
                print(f"❌ Différence détectée dans {k}")
                return False
        return True

    print("❌ Types incompatibles ou non pris en charge.")
    return False

# Exemple d'utilisation
file1 = "C:/Users/hasna/Desktop/PFA/extracted_features/UNet/c4.conv2_batch0.pt"
file2 = "C:/Users/hasna/Desktop/PFA/extracted_features/c4.conv2_batch0.pt"

if compare_pt_files(file1, file2):
    print("✅ Les modèles sont identiques !")
else:
    print("❌ Les modèles sont différents !")
