import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadScaledDotProductSelfAttention(nn.Module):
    def __init__(self, d_f: int, d_k: int, d_v: int, num_heads: int):
        """
        d_f is the feature dimension, d_k is the dimension of the key/query and d_v is the dimension of the value.
        d_k and d_v are usually reduced relative to single head scaled dot product attention to keep the overall computation similar
        (e.g. d_k = d_v = d_f / num_heads)
        """
        super().__init__()
        
        self.num_heads = num_heads
        self.d_k = torch.tensor(d_k, dtype=torch.float32)
        self.d_v = d_v
        
        # Linear layers for each head
        self.K_layers = nn.ModuleList([nn.Linear(d_f, d_k) for _ in range(num_heads)])
        self.Q_layers = nn.ModuleList([nn.Linear(d_f, d_k) for _ in range(num_heads)])
        self.V_layers = nn.ModuleList([nn.Linear(d_f, d_v) for _ in range(num_heads)])
        
        # Final linear layer to combine heads
        self.final_linear = nn.Linear(num_heads * d_v, d_f)
        
    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """
        Sequence is expected to be of shape (batch, seq_len, d_f).
        The output will be of shape (batch, seq_len, d_v)
        """
        head_outputs = []
        
        for i in range(self.num_heads):
            # Compute the key, query, and value vectors for every element in the sequence
            K = self.K_layers[i](sequence)  # (batch, seq_len, d_k)
            Q = self.Q_layers[i](sequence)  # (batch, seq_len, d_k)
            V = self.V_layers[i](sequence)  # (batch, seq_len, d_v)
            
            # Take the dot product of each query with all keys
            scores = torch.matmul(Q, K.transpose(1, 2))  # (batch, seq_len, seq_len) = (Q: (batch, seq_len, d_k) x K^T: (batch, d_k, seq_len))
            scores /= torch.sqrt(self.d_k) 
            
            # Apply softmax to get the attention weights
            attn_weights = F.softmax(scores, dim=-1)  # (batch, seq_len, seq_len)
            
            # Multiply the attention weights by the values to get the final output for this head
            head_output = torch.matmul(attn_weights, V)  # (batch, seq_len, d_v) = (attn_weights: (batch, seq_len, seq_len) x V: (batch, seq_len, d_v))
            head_outputs.append(head_output)
            
        # Concatenate all head outputs
        concatenated = torch.cat(head_outputs, dim=-1)  # (batch, seq_len, num_heads * d_v)
        
        # Final linear layer to combine heads
        output = self.final_linear(concatenated)  # (batch, seq_len, d_f)
        return output
    

class MultiHeadScaledDotProductCrossAttention(nn.Module):
    def __init__(self, d_f: int, d_k: int, d_v: int, num_heads: int):
        """
        d_f is the feature dimension, d_k is the dimension of the key/query and d_v is the dimension of the value.
        d_k and d_v are usually reduced relative to single head scaled dot product attention to keep the overall computation similar
        (e.g. d_k = d_v = d_f / num_heads)
        """
        super().__init__()
        
        self.num_heads = num_heads
        self.d_k = torch.tensor(d_k, dtype=torch.float32)
        self.d_v = d_v
        
        # Linear layers for each head
        self.K_layers = nn.ModuleList([nn.Linear(d_f, d_k) for _ in range(num_heads)])
        self.Q_layers = nn.ModuleList([nn.Linear(d_f, d_k) for _ in range(num_heads)])
        self.V_layers = nn.ModuleList([nn.Linear(d_f, d_v) for _ in range(num_heads)])
        
        # Final linear layer to combine heads
        self.final_linear = nn.Linear(num_heads * d_v, d_f)
        
    def forward(self, query_sequence: torch.Tensor, key_value_sequence: torch.Tensor) -> torch.Tensor:
        """
        query_sequence is expected to be of shape (batch, query_seq_len, d_f).
        key_value_sequence is expected to be of shape (batch, key_value_seq_len, d_f).
        The output will be of shape (batch, query_seq_len, d_v).
        In encoder-decoder attention, the query_sequence comes from the decoder and the key_value_sequence comes from the encoder.
        """
        head_outputs = []
        
        for i in range(self.num_heads):
            # Compute the key, query, and value vectors for every element in the sequences
            K = self.K_layers[i](key_value_sequence)  # (batch, key_value_seq_len, d_k)
            Q = self.Q_layers[i](query_sequence)      # (batch, query_seq_len, d_k)
            V = self.V_layers[i](key_value_sequence)  # (batch, key_value_seq_len, d_v)
            
            # Take the dot product of each query with all keys
            scores = torch.matmul(Q, K.transpose(1, 2))  # (batch, query_seq_len, key_value_seq_len) = (Q: (batch, seq_len, d_k) x K^T: (batch, d_k, seq_len))
            scores /= torch.sqrt(self.d_k)
            
            # Apply softmax to get the attention weights
            attn_weights = F.softmax(scores, dim=-1)  # (batch, query_seq_len, key_value_seq_len)
            
            # Multiply the attention weights by the values to get the final output for this head
            head_output = torch.matmul(attn_weights, V)  # (batch, query_seq_len, d_v) = (attn_weights: (batch, seq_len, seq_len) x V: (batch, seq_len, d_v))
            head_outputs.append(head_output)
            
        # Concatenate all head outputs
        concatenated = torch.cat(head_outputs, dim=-1)  # (batch, query_seq_len, num_heads * d_v)
        
        # Final linear layer to combine heads
        output = self.final_linear(concatenated)  # (batch, query_seq_len, d_f)
        return output
    

class MaskedMultiHeadScaledDotProductSelfAttention(nn.Module):
    def __init__(self, d_f: int, d_k: int, d_v: int, num_heads: int):
        """
        d_f is the feature dimension, d_k is the dimension of the key/query and d_v is the dimension of the value.
        d_k and d_v are usually reduced relative to single head scaled dot product attention to keep the overall computation similar
        (e.g. d_k = d_v = d_f / num_heads)
        """
        super().__init__()
        
        self.num_heads = num_heads
        self.d_k = torch.tensor(d_k, dtype=torch.float32)
        self.d_v = d_v
        
        # Linear layers for each head
        self.K_layers = nn.ModuleList([nn.Linear(d_f, d_k) for _ in range(num_heads)])
        self.Q_layers = nn.ModuleList([nn.Linear(d_f, d_k) for _ in range(num_heads)])
        self.V_layers = nn.ModuleList([nn.Linear(d_f, d_v) for _ in range(num_heads)])
        
        # Final linear layer to combine heads
        self.final_linear = nn.Linear(num_heads * d_v, d_f)
        
    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Sequence is expected to be of shape (batch, seq_len, d_f).
        Mask is expected to be of shape (batch, seq_len, seq_len), where mask[i,j] = 0 indicates that position j should not be attended to when processing position i.
        A causal mask will be a lower triangular matrix.
        The output will be of shape (batch, seq_len, d_v)
        """
        head_outputs = []
        
        for i in range(self.num_heads):
            # Compute the key, query, and value vectors for every element in the sequence
            K = self.K_layers[i](sequence)  # (batch, seq_len, d_k)
            Q = self.Q_layers[i](sequence)  # (batch, seq_len, d_k)
            V = self.V_layers[i](sequence)  # (batch, seq_len, d_v)
            
            # Take the dot product of each query with all keys
            scores = torch.matmul(Q, K.transpose(1, 2))  # (batch, seq_len, seq_len)
            scores /= torch.sqrt(self.d_k) 
            
            # Apply the mask: set scores where mask == 0 to a large negative value
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
            # Apply softmax to get the attention weights
            attn_weights = F.softmax(scores, dim=-1)  # (batch, seq_len, seq_len)
            
            # Multiply the attention weights by the values to get the final output for this head
            head_output = torch.matmul(attn_weights, V)  # (batch, seq_len, d_v)
            head_outputs.append(head_output)
            
        # Concatenate all head outputs
        concatenated = torch.cat(head_outputs, dim=-1)  # (batch, seq_len, num_heads * d_v)
        
        # Final linear layer to combine heads
        output = self.final_linear(concatenated)  # (batch, seq_len, d_f)
        return output
    

if __name__ == "__main__":
    # Simple test to verify the implementation
    batch_size = 2
    seq_len = 4
    d_f = 8
    d_k = 4
    d_v = 4
    num_heads = 2

    x = torch.rand(batch_size, seq_len, d_f)
    mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).repeat(batch_size, 1, 1)  # Causal mask

    self_attention = MultiHeadScaledDotProductSelfAttention(d_f, d_k, d_v, num_heads)
    output = self_attention(x)
    print(f"MultiHeadScaledDotProductSelfAttention:")
    print(f"Expected output shape: ({batch_size}, {seq_len}, {d_f})")
    print("Actual output shape:", tuple(output.shape))
    print(f"Match? {output.shape == (batch_size, seq_len, d_f)}")

    cross_attention = MultiHeadScaledDotProductCrossAttention(d_f, d_k, d_v, num_heads)
    output = cross_attention(x, x)
    print(f"MultiHeadScaledDotProductCrossAttention:")
    print(f"Expected output shape: ({batch_size}, {seq_len}, {d_f})")
    print("Actual output shape:", tuple(output.shape))
    print(f"Match? {output.shape == (batch_size, seq_len, d_f)}")
    
    masked_attention = MaskedMultiHeadScaledDotProductSelfAttention(d_f, d_k, d_v, num_heads)
    output = masked_attention(x, mask)
    print(f"MultiHeadScaledDotProductSelfAttention:")
    print(f"Expected output shape: ({batch_size}, {seq_len}, {d_f})")
    print("Actual output shape:", tuple(output.shape))
    print(f"Match? {output.shape == (batch_size, seq_len, d_f)}")