# test_external_models.py
# Test script to run external models with our data pipeline

import sys
import os
import torch
import numpy as np

# Add the external model path to sys.path
sys.path.insert(0, './Reading-Comprehension-Prediction-main/src')

from data import EyetrackingDataPreprocessor
from external_model_wrapper import ExternalModelWrapper
import constants as const


def test_external_model_integration():
    """
    Test function to verify integration between our data pipeline and external models.
    """
    print("Testing external model integration...")
    
    # Load configuration
    config = const.Config()
    
    # Create training dataset following the pattern from experiment.py
    print("Creating training dataset...")
    
    # Train word vector model on training folds
    train_folds = [fold for fold in range(5) if fold != 0]  # Use folds 1-4 for training
    word_vector_model = data_preprocessor.train_word_vector_model(folds=train_folds)
    
    # Create training dataset
    from data import EyetrackingDataset
    train_dataset = EyetrackingDataset(
        data_preprocessor,
        word_vector_model,
        folds=train_folds,
        batch_subjects=True,
        run=0,
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    
    # Get a sample to determine input size
    sample_X, sample_y, sample_subj = train_dataset[0]
    print(f"Sample X shape: {sample_X.shape}")
    print(f"Sample y shape: {sample_y.shape}")
    print(f"Sample subj: {sample_subj}")
    
    # Set up model configuration
    model_config = {
        "lr": 1e-3,
        "batch_size": 4,  # Small batch size for testing
        "output_size": config.class_num,
        "embedding_dim": 32,
        "lstm_hidden_size": 32,
        "dropout": 0.2,
        "linear1_out": 20,
        "linear2_out": 16,
        "gsf_dim": 8,
        "gsf_out_dim": 8,
        "after_cat_fc_hidden_dim": 32,
        "num_pos": 20,
        "num_content": 100,
    }
    
    print("Creating external model wrapper...")
    try:
        # Create external model
        external_model = ExternalModelWrapper(
            input_size=sample_X.shape[-1],  # Last dimension is feature size
            config=model_config,
            external_model_name="beyelstm"
        )
        
        print("External model created successfully!")
        print(f"Model architecture:\n{external_model}")
        
        # Test forward pass
        print("\nTesting forward pass...")
        with torch.no_grad():
            # Use a small subset of the data
            test_loader = torch.utils.data.DataLoader(
                train_dataset, 
                batch_size=min(2, len(train_dataset)), 
                shuffle=False
            )
            
            for i, (X_batch, y_batch, subj_batch) in enumerate(test_loader):
                if i >= 1:  # Only test one batch
                    break
                    
                print(f"Batch {i}: X shape: {X_batch.shape}, y shape: {y_batch.shape}")
                
                # Forward pass
                pred = external_model._predict(X_batch, subj_mean=train_dataset.batch_subjects)
                print(f"Prediction shape: {pred.shape}")
                print(f"Prediction: {pred}")
                
        print("\nSUCCESS: External model integration test passed!")
        
        # Now try training for a few epochs
        print("\nTesting training...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        trained_model = ExternalModelWrapper.train_model(
            data=train_dataset,
            epochs=2,  # Just a couple of epochs for testing
            device=device,
            config=model_config,
            patience=5
        )
        
        print("Training completed successfully!")
        
    except Exception as e:
        print(f"ERROR: Failed to create or test external model: {e}")
        import traceback
        traceback.print_exc()


def run_external_model_experiment():
    """
    Main function to run the experiment with external models.
    """
    print("Running external model experiment...")
    test_external_model_integration()


if __name__ == "__main__":
    run_external_model_experiment()