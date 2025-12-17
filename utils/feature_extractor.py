import torch
import os

class FeatureExtractor:
    def __init__(self, model, layers_to_hook, save_dir="extracted_features"):
        """
        Initialise l'extracteur de features.

        Args:
            model: Le modèle PyTorch (ex: UNet)
            layers_to_hook: Liste des noms des couches à hooker
            save_dir: Dossier où sauvegarder les features
        """
        self.model = model
        self.layers_to_hook = layers_to_hook
        self.features = {}
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Enregistrer les hooks
        self._register_hooks()

    def _get_module_by_name(self, module, access_string):
        """Accède à un sous-module par nom (ex: 'c4.conv2')."""
        names = access_string.split('.')
        for name in names:
            module = getattr(module, name)
        return module

    def _register_hooks(self):
        """Enregistre les hooks sur les couches spécifiées."""
        for layer_name in self.layers_to_hook:
            layer = self._get_module_by_name(self.model, layer_name)
            layer.register_forward_hook(self._hook_fn(layer_name))

    def _hook_fn(self, layer_name):
        """Crée une fonction hook pour capturer les features."""
        def fn(module, input, output):
            self.features[layer_name] = output.detach().cpu()
        return fn

    def get_feature_map(self, input_tensor, layer_name):
        self.features = {}  # reset
        self.model.eval()
        with torch.no_grad():
            _ = self.model(input_tensor.to(next(self.model.parameters()).device))
        if layer_name in self.features:
            return self.features[layer_name]
        else:
            raise ValueError(f"La couche {layer_name} n'a pas été capturée.")

    def save_features(self, batch_idx):
        """Sauvegarde les features capturées sur disque."""
        for layer_name, feat in self.features.items():
            save_path = os.path.join(self.save_dir, f"{layer_name}_batch{batch_idx}.pt")
            torch.save(feat, save_path)
            print(f"[INFO] Features de {layer_name} sauvegardées dans {save_path}")
        self.features.clear()
