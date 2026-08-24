from copy import deepcopy
import csv
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score
import os
from pathlib import Path

class trainer:
    def __init__(
        self,
        configs,
        model=None,
        device=None,
        criterion=None,
        optimizer=None,
        scheduler=None,
        loaders=None,
    ):
        self.model = model
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loaders = loaders

        # Best validation metrics
        self.best = float("inf")
        self.best_epoch = 0
        self.best_params = None
        self.best_nmse = None
        self.best_r2 = None

        # Current metrics
        self.mse = 0
        self.nmse = 0
        self.r_squared = 0

        # Store training history
        self.training_data = {
            "train_loss": [],
            "val_mse": [],
            "val_nmse": [],
            "val_r2": [],
            "val_acc10": [],
            "val_acc15": [],
        }

        self.parameter_name = configs.parameter_name
        self.parameter_path = (
            Path(__file__).parent /
            "model" /
            "parameter" /
            self.parameter_name
        )

        self.checkpoint_path = self.parameter_path / "checkpoint"
        self.log_path = self.parameter_path / "logs"

        self.checkpoint_path.mkdir(parents=True, exist_ok=True)
        self.log_path.mkdir(parents=True, exist_ok=True)

        self.num_epochs = configs.num_epochs
        self.batch_size = configs.batch_size
        self.patience = getattr(configs, "patience", None)

    def train(self):
        self.model.train()

        self.training_data["train_loss"] = []
        self.training_data["val_mse"] = []
        self.training_data["val_nmse"] = []
        self.training_data["val_r2"] = []
        self.training_data["val_acc10"] = []
        self.training_data["val_acc15"] = []

        epochs_no_improve = 0

        for epoch in range(self.num_epochs):

            loss_sum = 0

            # ------------------------
            # Training
            # ------------------------
            self.model.train()

            for batch in self.loaders["train"]:

                self.optimizer.zero_grad()

                out = self.model(batch)
                out = out.to(torch.float32)

                loss = self.criterion(
                    out,
                    batch.y.to(self.device).to(torch.float32)
                )

                loss.backward()

                self.optimizer.step()

                loss_sum += (
                    loss.item()
                    * len(batch.y)
                    / len(self.loaders["train"].dataset)
                )

            self.scheduler.step()

            train_loss = loss_sum ** 0.5

            # ------------------------
            # Validation
            # ------------------------
            mse, nmse, r_squared, acc10, acc15 = self.valid()

            # ------------------------
            # Save training history
            # ------------------------
            self.training_data["train_loss"].append(train_loss)
            self.training_data["val_mse"].append(mse)
            self.training_data["val_nmse"].append(nmse)
            self.training_data["val_r2"].append(r_squared)
            self.training_data["val_acc10"].append(acc10)
            self.training_data["val_acc15"].append(acc15)

            # ------------------------
            # Save checkpoints
            # ------------------------
            prev_best = self.best
            self.save_best(
                epoch=epoch + 1,
                mse=mse,
                nmse=nmse,
                r_squared=r_squared,
            )
            improved = self.best < prev_best
            epochs_no_improve = 0 if improved else epochs_no_improve + 1

            # ------------------------
            # Print progress
            # ------------------------
            print(
            f"Epoch [{epoch+1}/{self.num_epochs}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"MSE: {mse:.6f} | "
            f"NMSE: {nmse:.6f} | "
            f"R²: {r_squared:.4f} | "
            f"Acc@10%: {acc10:.2%} | "
            f"Acc@15%: {acc15:.2%}"
            + ("" if improved else f" | no improve: {epochs_no_improve}"
               + (f"/{self.patience}" if self.patience else ""))
            )

            # ------------------------
            # Early stopping
            # ------------------------
            if self.patience is not None and epochs_no_improve >= self.patience:
                print(
                    f"Early stopping at epoch {epoch+1}: "
                    f"val MSE hasn't improved for {self.patience} epochs "
                    f"(best={self.best:.6f} at epoch {self.best_epoch})"
                )
                break

    def save_best(self, epoch, mse, nmse, r_squared):

        if mse < self.best:

            self.best = mse
            self.best_epoch = epoch

            self.best_params = deepcopy(self.model.state_dict())

            self.best_nmse = nmse
            self.best_r2 = r_squared

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_mse": mse,
                "best_nmse": nmse,
                "best_r2": r_squared,
            }

            torch.save(
                checkpoint,
                self.checkpoint_path / "best_checkpoint.pth",
            )

    def valid(self):
        return self.calculate_metrics(self.loaders["valid"])




    def calculate_metrics(self, data):

        self.model.eval()

        y = []
        pred = []

        for batch in data:
            out = self.model(batch)
            pred.extend(out.detach().cpu().numpy())
            y.extend(batch.y.detach().cpu().numpy())

        pred = np.array(pred)
        y = np.array(y)

        # Un-squash log(time) back to raw seconds -- must match evaluate.py's
        # evaluate_csv and train_multi_model.py's evaluate_feature_set exactly,
        # so these numbers mean the same thing as the external/QAOA results,
        # not a log-space lookalike.
        pred = np.exp(pred)
        y = np.exp(y)

        # -----------------------------
        # MSE (raw seconds)
        # -----------------------------
        mse = np.mean((y - pred) ** 2)

        # -----------------------------
        # NMSE (raw seconds)
        # -----------------------------
        variance = np.var(y)
        nmse = mse / (variance + 1e-12)

        # -----------------------------
        # R² (raw seconds)
        # -----------------------------
        r_squared = r2_score(y, pred)

        # -----------------------------
        # Accuracy within 10% and 15% (raw seconds)
        # -----------------------------
        relative_error = np.abs(pred - y) / np.maximum(y, 1e-8)

        correct10 = np.sum(relative_error <= 0.10)
        correct15 = np.sum(relative_error <= 0.15)

        total = len(y)

        acc10 = correct10 / total
        acc15 = correct15 / total

        return (
            mse,
            nmse,
            r_squared,
            acc10,
            acc15,
        )

    def test(self):

        checkpoint = torch.load(
            self.checkpoint_path / "best_checkpoint.pth",
            weights_only=False,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        mse, nmse, r2, acc10, acc15 = self.calculate_metrics(
            self.loaders["test"]
        )

        self.training_data["test_mse"] = mse
        self.training_data["test_nmse"] = nmse
        self.training_data["test_r2"] = r2
        self.training_data["test_acc10"] = acc10
        self.training_data["test_acc15"] = acc15



    def saveall(self):

        mydict = {}

        # training
        mydict["train_loss"] = self.training_data["train_loss"]

        # validation
        mydict["val_mse"] = self.training_data["val_mse"]
        mydict["val_nmse"] = self.training_data["val_nmse"]
        mydict["val_r2"] = self.training_data["val_r2"]
        mydict["val_acc10"] = self.training_data["val_acc10"]
        mydict["val_acc15"] = self.training_data["val_acc15"]

        # test
        mydict["test_mse"] = self.training_data["test_mse"]
        mydict["test_nmse"] = self.training_data["test_nmse"]
        mydict["test_r2"] = self.training_data["test_r2"]
        mydict["test_acc10"] = self.training_data["test_acc10"]
        mydict["test_acc15"] = self.training_data["test_acc15"]

        # best model info
        mydict["best"] = self.best
        mydict["best_epoch"] = self.best_epoch

        torch.save(
            mydict,
            str(self.parameter_path / "all_results.pth")
        )

        # also save just the test results as CSV, easier to open than the .pth
        test_path = self.parameter_path / "test_results.csv"
        with open(test_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["test_mse", "test_nmse", "test_r2", "test_acc10", "test_acc15", "best_epoch", "best_val_mse"])
            writer.writerow([
                self.training_data["test_mse"],
                self.training_data["test_nmse"],
                self.training_data["test_r2"],
                self.training_data["test_acc10"],
                self.training_data["test_acc15"],
                self.best_epoch,
                self.best,
            ])
        print(f"Saved test results to {test_path}")

    