# data_adapter.py
# Adapter to convert our data format to the external model format

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional
import constants as const
from data import EyetrackingDataPreprocessor, EyetrackingDataset


class ExternalModelDataAdapter:
    """
    Adapter class to convert our existing data format to the format required by external models.
    Our data: (batch_size, sentences, time_steps, features)
    External models expect: Various formats including fixation features, IA features, etc.
    """
    
    def __init__(self, config):
        self.config = config
        
    def convert_our_format_to_external(self, X: torch.Tensor, y: torch.Tensor):
        """
        Convert our data format to the format expected by external models.
        
        Our format: (batch_size, sentences, time_steps, features)
        External format needs: eyes, labels, fixation_features, etc.
        """
        # Extract the basic components
        batch_size, sentences, time_steps, features = X.shape
        
        # Flatten the sentences dimension to treat each sentence separately
        X_flat = X.view(batch_size * sentences, time_steps, features)
        
        # For the external models, we need to create appropriate feature representations
        # Based on the external model requirements, we'll extract meaningful eye-tracking features
        
        # The external models typically expect:
        # - eyes: eye tracking features for each interest area (IA)
        # - labels: ground truth labels
        # - fixation_features: features for each fixation
        # - other features like scanpath, etc.
        
        # For simplicity, let's map our features to their expected format
        # We'll use the aggregated sentence-level features as the "IA" features
        
        # Create IA features by aggregating across time steps
        ia_features = torch.mean(X_flat, dim=1)  # Shape: (batch_size * sentences, features)
        
        # Reshape back to batch format
        ia_features = ia_features.view(batch_size, sentences, features)
        
        # Duplicate labels for each sentence in the batch
        expanded_labels = y.expand(-1, sentences).contiguous().view(-1)  # Shape: (batch_size * sentences,)
        
        return {
            'eyes': ia_features,
            'labels': expanded_labels,
            'fixation_features': X_flat,  # Using the raw time-step data as fixation features
            'scanpath': torch.arange(time_steps).expand(batch_size, sentences, time_steps),  # Simple scanpath
            'trial_level_features': torch.mean(X, dim=(2, 3)),  # Average across time and features
        }

    def create_external_compatible_dataset(self, our_dataset: EyetrackingDataset):
        """
        Create a dataset that is compatible with external models.
        """
        return ExternalCompatibleDataset(our_dataset, self)


class ExternalCompatibleDataset(Dataset):
    """
    A dataset wrapper that converts our data format to external model format.
    """
    
    def __init__(self, original_dataset: EyetrackingDataset, adapter: ExternalModelDataAdapter):
        self.original_dataset = original_dataset
        self.adapter = adapter
        
    def __len__(self):
        return len(self.original_dataset)
        
    def __getitem__(self, idx):
        # Get data from our original dataset
        X, y, subj = self.original_dataset[idx]
        
        # Convert to external format
        converted_data = self.adapter.convert_our_format_to_external(
            X.unsqueeze(0),  # Add batch dimension
            y.unsqueeze(0)   # Add batch dimension
        )
        
        # Return in the format expected by external models
        # For eyes-only models, they typically expect (eyes, labels)
        return converted_data['eyes'].squeeze(0), converted_data['labels'].squeeze(0)


def create_external_model_dataset(data_processor: EyetrackingDataPreprocessor, split="train"):
    """
    Factory function to create datasets for external models using our data pipeline.
    """
    config = const.Config()
    adapter = ExternalModelDataAdapter(config)
    
    # Create our standard dataset
    our_dataset = EyetrackingDataset(data_processor, split=split)
    
    # Wrap it with the adapter
    external_dataset = ExternalCompatibleDataset(our_dataset, adapter)
    
    return external_dataset


def create_external_model_dataloader(data_processor: EyetrackingDataPreprocessor, split="train", batch_size=32):
    """
    Create a dataloader compatible with external models using our data pipeline.
    """
    dataset = create_external_model_dataset(data_processor, split)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"))