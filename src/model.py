import torch.nn as nn

ACTIVATIONS = {
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}


class SpamMLP(nn.Module):

    def __init__(self, input_size, hidden_sizes=(512, 128), activation="relu", dropout=0.5):
        super().__init__()

        if len(hidden_sizes) < 2:
            raise ValueError("The brief requires at least two hidden layers.")

        activation_layer = ACTIVATIONS[activation]

        layers = []
        previous_size = input_size
        for size in hidden_sizes:
            layers.append(nn.Linear(previous_size, size))
            layers.append(activation_layer())
            layers.append(nn.Dropout(dropout))
            previous_size = size

        # Output layer: one neuron = logit for the "spam" class
        layers.append(nn.Linear(previous_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(1)


def describe_layer(layer):
    """Short, readable description of one layer."""
    if isinstance(layer, nn.Linear):
        return "Linear", f"{layer.in_features} -> {layer.out_features}"
    if isinstance(layer, nn.Dropout):
        return "Dropout", f"p = {layer.p}"
    return type(layer).__name__, ""


def describe_model(model):
    """Return a text table: layer, input -> output, parameters (Task 3)."""
    header = f"{'#':<4}{'Layer':<10}{'Details':<16}{'Parameters':>12}"
    lines = [header, "-" * len(header)]
    total = 0
    for i, layer in enumerate(model.network):
        kind, details = describe_layer(layer)
        n_params = sum(p.numel() for p in layer.parameters())
        total += n_params
        lines.append(f"{i:<4}{kind:<10}{details:<16}{n_params:>12,}")
    lines.append("-" * len(header))
    lines.append(f"{'Total trainable parameters':<30}{total:>12,}")
    return "\n".join(lines), total
