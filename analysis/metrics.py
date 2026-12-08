"""Finite-pool predictive multiplicity measures."""
import numpy as np


def eligible_mask(validation_errors, validation_size, tolerance):
    """Retain models within an absolute validation-error-rate gap."""
    errors = np.asarray(validation_errors)
    return errors <= errors.min() + tolerance * validation_size


def disagreement(predictions, reference_index, eligible):
    """Return ambiguity (union) and discrepancy (largest single change)."""
    predictions = np.asarray(predictions)
    differences = predictions[eligible] != predictions[reference_index]
    return differences.any(axis=0).mean(), differences.mean(axis=1).max()
