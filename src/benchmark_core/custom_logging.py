import csv
import os


class Log:
    def __init__(self, output_file: str = "train_log.csv", base_dir: str = "reports"):
        self.records = []
        os.makedirs(base_dir, exist_ok=True)
        self.output_file = os.path.join(base_dir, output_file)

        with open(self.output_file, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["mini_batches", "samples", "gradients", "train_loss"])

    def log(self, mini_batches: int, samples: int, gradients: int, train_loss: float, save_interval: int):
        self.records.append((mini_batches, samples, gradients, train_loss))
        if mini_batches % save_interval == 0:
            self.save_to_csv()

    def save_to_csv(self):
        with open(self.output_file, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(self.records)
        self.records.clear()
