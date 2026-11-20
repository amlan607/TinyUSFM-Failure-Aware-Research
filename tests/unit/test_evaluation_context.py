"""Toy PyTorch layers test infrastructure only, not segmentation performance."""

import pytest
import torch
from torch import nn

from tinyusfm_research.evaluation import evaluation_context


def test_eval_prevents_batchnorm_updates_and_disables_gradients():
    model = nn.Sequential(nn.BatchNorm1d(2), nn.Dropout(0.5))
    model.train()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with evaluation_context(model):
        assert all(not module.training for module in model.modules())
        assert not torch.is_grad_enabled()
        inputs = torch.ones(4, 2, requires_grad=True)
        outputs = model(inputs)
        assert not outputs.requires_grad
        assert torch.equal(outputs, model(inputs))
    assert model.training
    assert torch.is_grad_enabled()
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_mixed_modes_are_restored_even_on_exception():
    model = nn.Sequential(nn.Linear(2, 2), nn.Sequential(nn.Dropout(0.5)))
    model.train()
    model[1].eval()
    modes = [module.training for module in model.modules()]
    with pytest.raises(RuntimeError, match="synthetic"):
        with evaluation_context(model):
            raise RuntimeError("synthetic failure")
    assert [module.training for module in model.modules()] == modes
    assert torch.is_grad_enabled()


def test_nested_context_restores_inner_then_outer_modes():
    model = nn.Sequential(nn.Dropout(0.5))
    model.train()
    with evaluation_context(model):
        with evaluation_context(model):
            assert not model.training
        assert not model.training
        assert not torch.is_grad_enabled()
    assert model.training
