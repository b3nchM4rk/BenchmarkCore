import torch.nn as nn

class StudentsPerformanceLight(nn.Module):
    def __init__(self, input_size=13, output_size=5):
        super(StudentsPerformanceLight, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 5),
            nn.ReLU(),
            nn.Linear(5, output_size)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.fc(x)