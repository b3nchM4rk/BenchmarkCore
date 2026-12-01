from benchmark_core.networks.presets import mlp

MODELS = {
    "credit_score_light": lambda n_features, n_classes: mlp(n_features, n_classes, (256, 256)),
    "credit_score_medium": lambda n_features, n_classes: mlp(n_features, n_classes, (256, 256, 64)),
    "credit_score_heavy": lambda n_features, n_classes: mlp(n_features, n_classes, (256, 256, 128, 64)),
}
