import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductSelfAttention(nn.Module):
    def __init__(self, d_f: int, d_k: int, d_v: int):
        """d_f is the feature dimension, d_k is the dimension of the key/query and d_v is the dimension of the value"""
        super().__init__()
        
        self.d_k = torch.tensor(d_k, dtype=torch.float32)
        
        # These aren't necessary if the input is already the right dimension (i.e. d_f == d_k == d_v)
        self.K = nn.Linear(d_f, d_k)
        self.Q = nn.Linear(d_f, d_k)
        self.V = nn.Linear(d_f, d_v)
        
    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """
        Sequence is expected to be of shape (batch, seq_len, d_f).
        The output will be of shape (batch, seq_len, d_v)
        """
        
        # Compute the key, query, and value vectors for every element in the sequence
        K = self.K(sequence)  # (batch, seq_len, d_k)
        Q = self.Q(sequence)  # (batch, seq_len, d_k)
        V = self.V(sequence)  # (batch, seq_len, d_v)
        
        # Take the dot product of each query with all keys (done simultaneously as a matrix multiplication for efficiency)
        scores = torch.matmul(Q, K.transpose(1, 2))  # (batch, seq_len, seq_len) = (Q: (batch, seq_len, d_k) x K^T: (batch, d_k, seq_len))
        scores /= torch.sqrt(self.d_k) # This line makes it scaled dot-product attention instead of just normal dot-product attention
        
        # Apply softmax to get the attention weights
        attn_weights = F.softmax(scores, dim=-1)  # (batch, seq_len, seq_len)
        
        # Multiply the attention weights by the values to get the final output
        output = torch.matmul(attn_weights, V)  # (batch, seq_len, d_v) = (attn_weights: (batch, seq_len, seq_len) x V: (batch, seq_len, d_v))
        return output
    

class ScaledDotProductCrossAttention(nn.Module):
    def __init__(self, d_f: int, d_k: int, d_v: int):
        """d_f is the feature dimension, d_k is the dimension of the key/query and d_v is the dimension of the value"""
        super().__init__()
        
        self.d_k = torch.tensor(d_k, dtype=torch.float32)
        
        # These aren't necessary if the input is already the right dimension (i.e. d_f == d_k == d_v)
        self.K = nn.Linear(d_f, d_k)
        self.Q = nn.Linear(d_f, d_k)
        self.V = nn.Linear(d_f, d_v)
        
    def forward(self, query_sequence: torch.Tensor, key_value_sequence: torch.Tensor) -> torch.Tensor:
        """
        query_sequence is expected to be of shape (batch, query_seq_len, d_f).
        key_value_sequence is expected to be of shape (batch, key_value_seq_len, d_f).
        The output will be of shape (batch, query_seq_len, d_v).
        In encoder-decoder attention, the query_sequence comes from the decoder and the key_value_sequence comes from the encoder.
        """
        
        # Compute the key, query, and value vectors
        K = self.K(key_value_sequence)      # (batch, key_value_seq_len, d_k)
        Q = self.Q(query_sequence)          # (batch, query_seq_len, d_k)
        V = self.V(key_value_sequence)      # (batch, key_value_seq_len, d_v)
        
        # Take the dot product of each query with all keys
        scores = torch.matmul(Q, K.transpose(1, 2))  # (batch, query_seq_len, key_value_seq_len)
        scores /= torch.sqrt(self.d_k) # This line makes it scaled dot-product attention instead of just normal dot-product attention
        
        # Apply softmax to get the attention weights
        attn_weights = F.softmax(scores, dim=-1)  # (batch, query_seq_len, key_value_seq_len)
        
        # Multiply the attention weights by the values to get the final output
        output = torch.matmul(attn_weights, V)  # (batch, query_seq_len, d_v)
        return output
    

if __name__ == "__main__":
    # Simple test cases
    batch_size = 2
    seq_len = 4
    d_f = 8
    d_k = 8
    d_v = 8
    
    sample_sequence = torch.randn(batch_size, seq_len, d_f)
    
    self_attention = ScaledDotProductSelfAttention(d_f, d_k, d_v)
    output = self_attention(sample_sequence)
    print(f"ScaledDotProductSelfAttention:")
    print(f"Expected output shape: ({batch_size}, {seq_len}, {d_f})")
    print("Actual output shape:", tuple(output.shape))
    print(f"Match? {output.shape == (batch_size, seq_len, d_f)}")
    
    cross_attention = ScaledDotProductCrossAttention(d_f, d_k, d_v)
    output = cross_attention(sample_sequence, sample_sequence)
    print(f"ScaledDotProductCrossAttention:")
    print(f"Expected output shape: ({batch_size}, {seq_len}, {d_f})")
    print("Actual output shape:", tuple(output.shape))
    print(f"Match? {output.shape == (batch_size, seq_len, d_f)}")