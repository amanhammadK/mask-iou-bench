import pytest
from src.data_loader import load_dummy_finance_data

def test_data_loader():
    dataset = load_dummy_finance_data()
    assert len(dataset) == 5
    assert "text" in dataset.column_names
    assert "label" in dataset.column_names

def test_data_labels():
    dataset = load_dummy_finance_data()
    labels = dataset['label']
    assert all(isinstance(l, int) for l in labels)
