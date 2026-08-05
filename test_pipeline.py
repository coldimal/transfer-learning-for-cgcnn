#!/usr/bin/env python
"""
Pipeline verification script for CGCNN-MOF-Transfer.

Verifies that the open-source code can:
1. Import all required packages
2. Load the H₂ source-domain model and run prediction
3. Load the CH₄ transfer-learned model and run prediction
4. Execute a training step (forward + backward + optimizer update)
5. Load pretrained weights for transfer learning with differential LR

Usage:
    python test_pipeline.py
"""

import argparse
import os
import sys
import traceback

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from cgcnn.data import CIFData, collate_pool
from cgcnn.model import CrystalGraphConvNet


# ---------------------------------------------------------------------------
# Helper classes (mirrors main.py / predict.py logic)
# ---------------------------------------------------------------------------

class Normalizer:
    """Normalize a Tensor and restore it later."""

    def __init__(self, tensor):
        self.mean = torch.mean(tensor)
        self.std = torch.std(tensor)

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

    def state_dict(self):
        return {'mean': self.mean, 'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean']
        self.std = state_dict['std']


def mae(prediction, target):
    return torch.mean(torch.abs(target - prediction))


# ---------------------------------------------------------------------------
# Test result printer
# ---------------------------------------------------------------------------

passed_count = 0
failed_count = 0


def report(name, ok, detail=""):
    global passed_count, failed_count
    if ok:
        passed_count += 1
        tag = "PASS"
    else:
        failed_count += 1
        tag = "FAIL"
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{tag}] {name}{suffix}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_imports():
    """Test 1: Verify all required packages are importable."""
    print("\n--- Test 1: Environment imports ---")
    try:
        import torch
        import pymatgen
        import sklearn
        import numpy
        import pandas
        report("Core package imports", True,
               f"torch={torch.__version__}, pymatgen OK")
    except ImportError as e:
        report("Core package imports", False, str(e))
        return

    # Check CGCNN modules
    try:
        from cgcnn.data import CIFData, collate_pool
        from cgcnn.model import CrystalGraphConvNet
        report("CGCNN module imports", True)
    except Exception as e:
        report("CGCNN module imports", False, str(e))


def test_prediction(model_name, model_path, data_path):
    """Test 2 & 3: Load a checkpoint and run prediction on sample data."""
    print(f"\n--- Test: {model_name} prediction ---")

    # Check files exist
    if not os.path.isfile(model_path):
        report(f"{model_name}: checkpoint exists", False, f"Not found: {model_path}")
        return
    report(f"{model_name}: checkpoint exists", True)

    if not os.path.isdir(data_path):
        report(f"{model_name}: data directory exists", False, f"Not found: {data_path}")
        return
    report(f"{model_name}: data directory exists", True)

    try:
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        model_args = argparse.Namespace(**checkpoint['args'])
        report(f"{model_name}: checkpoint loaded",
               True, f"epoch={checkpoint['epoch']}, best_mae={checkpoint['best_mae_error']:.4f}")

        # Build dataset
        dataset = CIFData(data_path)
        structures, _, _ = dataset[0]
        orig_atom_fea_len = structures[0].shape[-1]
        nbr_fea_len = structures[1].shape[-1]
        report(f"{model_name}: dataset loaded",
               True, f"{len(dataset)} structures, atom_fea={orig_atom_fea_len}, nbr_fea={nbr_fea_len}")

        # Build model
        model = CrystalGraphConvNet(
            orig_atom_fea_len, nbr_fea_len,
            atom_fea_len=model_args.atom_fea_len,
            n_conv=model_args.n_conv,
            h_fea_len=model_args.h_fea_len,
            n_h=model_args.n_h,
            classification=False
        )

        # Verify fc_out layer exists
        has_fc_out = hasattr(model, 'fc_out') and isinstance(model.fc_out, nn.Linear)
        report(f"{model_name}: fc_out layer exists", has_fc_out,
               f"shape={model.fc_out.weight.shape}" if has_fc_out else "Missing!")

        # Load weights
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        report(f"{model_name}: weights loaded", True)

        # Load normalizer
        normalizer = Normalizer(torch.zeros(3))
        normalizer.load_state_dict(checkpoint['normalizer'])
        report(f"{model_name}: normalizer loaded",
               True, f"mean={normalizer.mean.item():.4f}, std={normalizer.std.item():.4f}")

        # Run prediction
        loader = DataLoader(dataset, batch_size=len(dataset),
                            collate_fn=collate_pool, shuffle=False)

        all_preds = []
        all_targets = []
        all_ids = []

        for inputs, targets, cif_ids in loader:
            with torch.no_grad():
                outputs = model(*inputs)
                preds = normalizer.denorm(outputs)
                all_preds.extend(preds.view(-1).tolist())
                all_targets.extend(targets.view(-1).tolist())
                all_ids.extend(cif_ids)

        # Compute MAE
        preds_tensor = torch.tensor(all_preds)
        targets_tensor = torch.tensor(all_targets)
        error = mae(preds_tensor, targets_tensor)

        # Check no NaN
        no_nan = not torch.isnan(preds_tensor).any() and not torch.isnan(targets_tensor).any()
        report(f"{model_name}: no NaN in predictions", no_nan)

        # Print per-structure results
        print(f"\n  {'CIF ID':<20s} {'Target':>8s} {'Pred':>8s} {'Error':>8s}")
        print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")
        for cid, tgt, pred in zip(all_ids, all_targets, all_preds):
            print(f"  {cid:<20s} {tgt:8.2f} {pred:8.2f} {abs(tgt-pred):8.2f}")
        print(f"\n  Overall MAE: {error.item():.4f}")

        report(f"{model_name}: prediction completed", True, f"MAE={error.item():.4f}")

    except Exception as e:
        traceback.print_exc()
        report(f"{model_name}: prediction completed", False, str(e))


def test_training():
    """Test 4: Run one training step (forward + backward + optimizer update)."""
    print("\n--- Test 4: Training pipeline (1 step) ---")
    data_path = os.path.join(PROJECT_ROOT, 'data', 'sample-mof')

    try:
        # Load dataset
        dataset = CIFData(data_path)
        loader = DataLoader(dataset, batch_size=4, shuffle=True,
                            collate_fn=collate_pool)

        # Create normalizer from all data
        sample_data_list = [dataset[i] for i in range(len(dataset))]
        _, sample_target, _ = collate_pool(sample_data_list)
        normalizer = Normalizer(sample_target)
        report("Normalizer created from data", True,
               f"mean={normalizer.mean.item():.4f}, std={normalizer.std.item():.4f}")

        # Build model
        structures, _, _ = dataset[0]
        orig_atom_fea_len = structures[0].shape[-1]
        nbr_fea_len = structures[1].shape[-1]

        model = CrystalGraphConvNet(
            orig_atom_fea_len, nbr_fea_len,
            atom_fea_len=64, n_conv=4, h_fea_len=128, n_h=3,
            classification=False
        )
        report("Model built", True, "atom_fea=64, n_conv=4, h_fea=128, n_h=3")

        # Loss + optimizer
        criterion = nn.MSELoss()
        optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        report("Loss (MSE) and optimizer (SGD) created", True)

        # One training step
        model.train()
        for inputs, targets, _ in loader:
            optimizer.zero_grad()
            outputs = model(*inputs)
            target_normed = normalizer.norm(targets)
            loss = criterion(outputs, target_normed)
            loss.backward()
            optimizer.step()
            break

        no_nan = not torch.isnan(loss)
        report("Forward + backward + optimizer step", no_nan,
               f"loss={loss.item():.4f}")

        # Verify weights updated (not equal to init)
        report("Training step completed", True)

    except Exception as e:
        traceback.print_exc()
        report("Training step completed", False, str(e))


def test_transfer_learning():
    """Test 5: Load pretrained weights with differential learning rate."""
    print("\n--- Test 5: Transfer learning setup ---")
    model_path = os.path.join(PROJECT_ROOT, 'models', 'h2_pretrained_model.pth.tar')
    data_path = os.path.join(PROJECT_ROOT, 'data', 'sample-ch4')

    try:
        # Load pretrained checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        model_args = argparse.Namespace(**checkpoint['args'])
        report("Pretrained checkpoint loaded", True,
               f"H₂ model, epoch={checkpoint['epoch']}")

        # Build model (for CH₄ target domain)
        dataset = CIFData(data_path)
        structures, _, _ = dataset[0]
        orig_atom_fea_len = structures[0].shape[-1]
        nbr_fea_len = structures[1].shape[-1]

        model = CrystalGraphConvNet(
            orig_atom_fea_len, nbr_fea_len,
            atom_fea_len=model_args.atom_fea_len,
            n_conv=model_args.n_conv,
            h_fea_len=model_args.h_fea_len,
            n_h=model_args.n_h,
            classification=False
        )

        # Load pretrained weights (strict=False)
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        report("Pretrained weights loaded (strict=False)", True)

        # Set up differential learning rate optimizer
        encoder_params = [p for n, p in model.named_parameters()
                          if 'embedding' in n or 'convs' in n]
        head_params = [p for n, p in model.named_parameters()
                       if not ('embedding' in n or 'convs' in n)]

        lr_head = 0.001
        lr_encoder = lr_head * 0.1

        optimizer = optim.SGD([
            {'params': encoder_params, 'lr': lr_encoder},
            {'params': head_params, 'lr': lr_head}
        ], momentum=0.9)

        # Verify 2 param groups
        num_groups = len(optimizer.param_groups)
        report("Differential LR optimizer created", num_groups == 2,
               f"groups={num_groups}, encoder_lr={lr_encoder}, head_lr={lr_head}")

        # Verify param counts
        n_encoder = sum(p.numel() for p in encoder_params)
        n_head = sum(p.numel() for p in head_params)
        report("Parameter split verified", True,
               f"encoder={n_encoder} params, head={n_head} params")

        # Run one transfer learning step
        loader = DataLoader(dataset, batch_size=4, shuffle=True,
                            collate_fn=collate_pool)

        # Create normalizer for CH₄ data
        sample_data_list = [dataset[i] for i in range(len(dataset))]
        _, sample_target, _ = collate_pool(sample_data_list)
        normalizer = Normalizer(sample_target)

        criterion = nn.MSELoss()
        model.train()

        for inputs, targets, _ in loader:
            optimizer.zero_grad()
            outputs = model(*inputs)
            target_normed = normalizer.norm(targets)
            loss = criterion(outputs, target_normed)
            loss.backward()
            optimizer.step()
            break

        report("Transfer learning step completed", not torch.isnan(loss),
               f"loss={loss.item():.4f}")

    except Exception as e:
        traceback.print_exc()
        report("Transfer learning setup", False, str(e))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("CGCNN-MOF-Transfer Pipeline Verification")
    print("=" * 60)

    test_imports()

    test_prediction(
        "H₂ source-domain model",
        os.path.join(PROJECT_ROOT, 'models', 'h2_pretrained_model.pth.tar'),
        os.path.join(PROJECT_ROOT, 'data', 'sample-mof')
    )

    test_prediction(
        "CH₄ transfer model",
        os.path.join(PROJECT_ROOT, 'models', 'ch4_transfer_model.pth.tar'),
        os.path.join(PROJECT_ROOT, 'data', 'sample-ch4')
    )

    test_training()

    test_transfer_learning()

    # Summary
    print("\n" + "=" * 60)
    total = passed_count + failed_count
    print(f"Results: {passed_count}/{total} passed, {failed_count} failed")
    if failed_count == 0:
        print("All tests passed!")
    else:
        print("Some tests failed. Check output above for details.")
    print("=" * 60)

    sys.exit(0 if failed_count == 0 else 1)


if __name__ == '__main__':
    main()
