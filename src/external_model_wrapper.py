# external_model_wrapper.py
# Wrapper to integrate external models with our training infrastructure

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Type, TypeVar, Tuple
import sys
import os

# Add the external model path to sys.path
sys.path.insert(0, './Reading-Comprehension-Prediction-main/src')

try:
    from models.beyelstm_model import BEyeLSTMModel
    from models.base_model import BaseModel
    from configs.model_args.model_specific_args.BEyeLSTMArgs import BEyeLSTMArgs, BEyeLSTMParams
    from configs.trainer_args import Base
    from configs.data_args import DataArgs
    from configs.data_path_args import DataPathArgs
    EXTERNAL_MODELS_AVAILABLE = True
except ImportError as e:
    print(f"External models not available: {e}")
    EXTERNAL_MODELS_AVAILABLE = False
    
from models import EyetrackingClassifier
import constants as const

T = TypeVar("T", bound="ExternalModelWrapper")

class ExternalModelWrapper(EyetrackingClassifier):
    """
    Wrapper class to integrate external models with our training infrastructure.
    Inherits from our base EyetrackingClassifier to maintain compatibility.
    """
    
    def __init__(self, input_size: int, config, external_model_name="beyelstm"):
        super().__init__(input_size, config)
        self.external_model_name = external_model_name
        self.config = config
        
        if not EXTERNAL_MODELS_AVAILABLE:
            raise ImportError("External models are not available. Check if the dependencies are properly installed.")
        
        self.model = self._create_external_model(input_size, config)
        
    def _create_external_model(self, input_size: int, config):
        """
        Create an instance of the external model based on the specified name.
        """
        if self.external_model_name.lower() == "beyelstm":
            return self._create_beyelstm_model(input_size, config)
        else:
            raise ValueError(f"Unknown external model: {self.external_model_name}")
    
    def _create_beyelstm_model(self, input_size: int, config):
        """
        Create BEyeLSTM model with appropriate parameters.
        """
        # Define model parameters based on our config
        model_params = BEyeLSTMParams(
            embedding_dim=config.get("embedding_dim", 128),
            hidden_dim=config.get("lstm_hidden_size", 64),
            dropout_rate=config.get("dropout", 0.3),
            lstm_block_fc1_out_dim=config.get("linear1_out", 50),
            lstm_block_fc2_out_dim=config.get("linear2_out", 32),
            fixations_dim=input_size,  # Use input_size as fixations dimension
            gsf_dim=config.get("gsf_dim", 10),
            gsf_out_dim=config.get("gsf_out_dim", 16),
            after_cat_fc_hidden_dim=config.get("after_cat_fc_hidden_dim", 64),
            num_pos=config.get("num_pos", 50),
            num_content=config.get("num_content", 1000),
        )
        
        model_args = BEyeLSTMArgs(
            model_params=model_params,
            batch_size=config.get("batch_size", 32),
            add_contrastive_loss=config.get("add_contrastive_loss", False),
        )
        
        # Create dummy data/trainer args since we're wrapping
        trainer_args = Base(
            learning_rate=config.get("lr", 1e-3),
            weight_decay=config.get("weight_decay", 1e-4),
            batch_size=config.get("batch_size", 32),
        )
        
        data_args = DataArgs()
        data_path_args = DataPathArgs()
        
        # Create the external model
        external_model = BEyeLSTMModel(
            model_args=model_args,
            trainer_args=trainer_args,
            data_args=data_args,
            data_path_args=data_path_args,
        )
        
        # Adjust the final layer to match our output size
        num_classes = config.get("output_size", 2)  # Default to binary classification
        external_model.fc2 = nn.Linear(
            in_features=external_model.fc2.in_features,
            out_features=num_classes
        )
        
        return external_model
    
    def initialize_model(self, input_size: int, config):
        # Model is already initialized in __init__
        pass
    
    def forward(self, input: torch.Tensor, pretrain: bool = False):
        """
        Forward pass for the external model.
        Note: The external models expect specific input formats, so we need to adapt accordingly.
        """
        # For now, we'll handle the case where input is (batch_size, sequence_length, features)
        if input.dim() == 3:
            batch_size, seq_len, features = input.shape
            
            # Create dummy inputs for the external model
            # These need to match the expected format of the external model
            x_pos = torch.randint(0, self.model.model_args.model_params.num_pos, 
                                  (batch_size, seq_len), dtype=torch.long)
            x_content = torch.randint(0, self.model.model_args.model_params.num_content, 
                                      (batch_size, seq_len), dtype=torch.long)
            x_gsf = torch.randn(batch_size, 1, self.model.model_args.model_params.gsf_dim)
            x_fixations = input  # Use the input as fixations data
            
            # Call the external model's forward method
            logits, _ = self.model(x_pos, x_content, x_gsf, x_fixations)
            
            return logits
        else:
            # Handle other input shapes as needed
            raise ValueError(f"Input dimension {input.dim()} not supported for external models")
    
    @classmethod
    def train_model(
        cls,
        data,
        min_epochs: int = 15,
        max_epochs: int = 100,
        dev_data=None,
        device: str = "cpu",
        config=None,
        patience=10,
        pretrained_model=None,
        visualizer=None,
        fold: int = 0,
        **kwargs
    ) -> Tuple["ExternalModelWrapper", int]:
        """
        Override train_model to work with external models.
        """
        if pretrained_model is None:
            # Calculate input size from the data
            sample_X, _, _ = next(iter(torch.utils.data.DataLoader(data, batch_size=1)))
            if sample_X.dim() == 4:  # (batch, sentences, timesteps, features)
                input_size = sample_X.shape[-1]
            elif sample_X.dim() == 3:  # (batch, timesteps, features)
                input_size = sample_X.shape[-1]
            else:
                raise ValueError(f"Unexpected input dimension: {sample_X.dim()}")
            
            model = cls(input_size, config, **kwargs)
        else:
            model = pretrained_model
            
        model.to(device)
        model.train()
        
        # Use Adam optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        
        # Training loop
        epoch_count = 0
        best_losses = [float("inf")] * patience
        
        for epoch in range(max_epochs):
            loader = torch.utils.data.DataLoader(
                data,
                batch_size=config["batch_size"],
                shuffle=const.Config().shuffle,
            )
            
            epoch_count += 1
            epoch_loss = 0
            num_batches = 0
            
            for batch_idx, (X, y, _) in enumerate(loader):
                X = X.to(device)
                
                # Adjust label format based on task
                if const.Config().mission == "classification":
                    y = y.to(device).long().squeeze(-1)  # Classification requires Long type
                else:
                    y = y.to(device).float()  # Regression requires Float type
                
                optimizer.zero_grad()
                
                # Forward pass
                y_pred = model._predict(X, subj_mean=data.batch_subjects)
                
                # Compute loss
                if const.Config().mission == "classification":
                    loss = F.cross_entropy(y_pred, y)
                else:
                    loss = F.l1_loss(y_pred, y)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else epoch_loss
            
            # Validation if dev_data is provided
            dev_loss = None
            if dev_data is not None:
                dev_loss = model.evaluate(dev_data, metric="loss", device=device, silent=True)
                model.train()
                
                # Early stopping logic
                if all(dev_loss > i for i in best_losses):
                    print(f"Early stopping triggered at epoch {epoch}")
                    break
                else:
                    best_losses.pop(0)
                    best_losses.append(dev_loss)
            
            print(f"Epoch {epoch}: Train Loss = {avg_epoch_loss:.4f}, Dev Loss = {dev_loss:.4f}" if dev_loss else f"Epoch {epoch}: Train Loss = {avg_epoch_loss:.4f}")
        
        return model

    def _predict(self, X: torch.Tensor, subj_mean: bool = False, pretrain: bool = False) -> torch.Tensor:
        """
        Override _predict to handle external model format
        """
        if X.dim() == 4:  # (batch, sentences, timesteps, features)
            # Flatten sentences dimension
            orig_shape = X.shape
            X_flat = X.view(orig_shape[0] * orig_shape[1], orig_shape[2], orig_shape[3])
            
            y_pred_flat = self(X_flat, pretrain)
            
            # Reshape back to (batch, sentences, output_size)
            y_pred = y_pred_flat.view(orig_shape[0], orig_shape[1], -1)
            
            if subj_mean:
                # Average over sentences for each subject
                y_pred = torch.mean(y_pred, dim=1)
            
            return y_pred
        elif X.dim() == 3:  # (batch, timesteps, features)
            return self(X, pretrain)
        else:
            raise ValueError(f"Unsupported input dimension: {X.dim()}")