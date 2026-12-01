from benchmark_core.networks.presets import mlp

MODELS = {
    "student_performance_light": lambda n_features, n_classes: mlp(n_features, n_classes, (16, 5)),
    "student_performance_medium": lambda n_features, n_classes: mlp(n_features, n_classes, (30, 12, 5)),
    "student_performance_heavy": lambda n_features, n_classes: mlp(n_features, n_classes, (30, 16, 8, 5)),
}
