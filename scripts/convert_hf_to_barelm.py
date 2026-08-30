#!/usr/bin/env python3
import argparse
import struct
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, AutoConfig

MAGIC = 0x424D4C4D  # "BMLM"
VERSION = 1
QK4_0 = 32

def quantize_q4_0(tensor: np.ndarray) -> bytes:
    assert tensor.ndim == 2, "Tensor must be 2D"
    rows, cols = tensor.shape
    assert cols % QK4_0 == 0, f"Columns ({cols}) must be divisible by {QK4_0}"
    
    flat = tensor.flatten()
    n_blocks = flat.size // QK4_0
    blocks = flat.reshape(n_blocks, QK4_0)

    # Positive scale factor
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = (max_abs / 7.0).astype(np.float32)
    scales[scales == 0] = 1.0
    
    # Quantize to signed [-8, 7]
    q = np.round(blocks / scales[:, None])
    q = np.clip(q, -8, 7).astype(np.int8)

    # Shift to unsigned [0, 15] for 4-bit nibble packing
    low = (q[:, :16] + 8).astype(np.uint8)
    high = (q[:, 16:] + 8).astype(np.uint8)
    packed_nibbles = low | (high << 4)

    output = bytearray()
    scale_bytes = scales.astype(np.float16).view(np.uint8).reshape(n_blocks, 2)
    
    for i in range(n_blocks):
        output.extend(scale_bytes[i])
        output.extend(packed_nibbles[i])
        
    return bytes(output)

def write_padded(f, data: bytes, alignment: int = 64):
    f.write(data)
    cur = f.tell()
    pad = (alignment - (cur % alignment)) % alignment
    if pad > 0:
        f.write(b'\x00' * pad)

def main():
    parser = argparse.ArgumentParser(description="Convert & Quantize HuggingFace Model to BareLM Binary Format")
    parser.add_argument("--model-id", type=str, required=True, help="HF Model ID")
    parser.add_argument("--out", type=str, required=True, help="Output .bin file path")
    args = parser.parse_args()

    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Downloading snapshot and config for: {args.model_id}")
    model_dir = snapshot_download(
        repo_id=args.model_id,
        allow_patterns=["*.json", "*.safetensors", "*.txt"],
        ignore_patterns=["*.bin", "*.pt", "*.msgpack"]
    )

    config = AutoConfig.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    dim = config.hidden_size
    hidden_dim = config.intermediate_size
    n_layers = config.num_hidden_layers
    n_heads = config.num_attention_heads
    n_kv_heads = getattr(config, "num_key_value_heads", n_heads)
    vocab_size = config.vocab_size
    max_seq_len = getattr(config, "max_position_embeddings", 2048)
    rope_theta = getattr(config, "rope_theta", 10000.0)
    norm_eps = getattr(config, "rms_norm_eps", 1e-5)

    print(f"[*] Model Config: dim={dim}, layers={n_layers}, heads={n_heads}, kv_heads={n_kv_heads}, vocab={vocab_size}")

    state_dict = {}
    safetensor_files = sorted(list(Path(model_dir).glob("*.safetensors")))
    for st_path in safetensor_files:
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)

    with open(args.out, "wb") as f:
        # Header (60 bytes matching ModelConfig struct)
        header = struct.pack(
            "=IIIIIIIIIff16s",
            MAGIC, VERSION, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
            vocab_size, max_seq_len, rope_theta, norm_eps, b'\x00' * 16
        )
        f.write(header)

        # Vocabulary Table
        vocab = tokenizer.get_vocab()
        f.write(struct.pack("=I", len(vocab)))
        for token, _ in sorted(vocab.items(), key=lambda x: x[1]):
            token_bytes = token.encode("utf-8")
            f.write(struct.pack("=I", len(token_bytes)))
            f.write(token_bytes)
            f.write(struct.pack("=f", 0.0))

        cur = f.tell()
        pad = (64 - (cur % 64)) % 64
        if pad > 0:
            f.write(b'\x00' * pad)

        def get_tensor(key: str) -> np.ndarray:
            return state_dict[key].to(torch.float32).numpy()

        print("[*] Writing sequential tensor payload...")

        # Embedding Table
        write_padded(f, get_tensor("model.embed_tokens.weight").tobytes())

        for l in range(n_layers):
            write_padded(f, get_tensor(f"model.layers.{l}.input_layernorm.weight").tobytes())
            write_padded(f, quantize_q4_0(get_tensor(f"model.layers.{l}.self_attn.q_proj.weight")))
            write_padded(f, quantize_q4_0(get_tensor(f"model.layers.{l}.self_attn.k_proj.weight")))
            write_padded(f, quantize_q4_0(get_tensor(f"model.layers.{l}.self_attn.v_proj.weight")))
            write_padded(f, quantize_q4_0(get_tensor(f"model.layers.{l}.self_attn.o_proj.weight")))
            write_padded(f, get_tensor(f"model.layers.{l}.post_attention_layernorm.weight").tobytes())
            write_padded(f, quantize_q4_0(get_tensor(f"model.layers.{l}.mlp.gate_proj.weight")))
            write_padded(f, quantize_q4_0(get_tensor(f"model.layers.{l}.mlp.up_proj.weight")))
            write_padded(f, quantize_q4_0(get_tensor(f"model.layers.{l}.mlp.down_proj.weight")))

        write_padded(f, get_tensor("model.norm.weight").tobytes())

        if "lm_head.weight" in state_dict:
            head = get_tensor("lm_head.weight")
        else:
            head = get_tensor("model.embed_tokens.weight")
        write_padded(f, quantize_q4_0(head))

    print(f"[+] Model export complete: {args.out}")

if __name__ == "__main__":
    main()