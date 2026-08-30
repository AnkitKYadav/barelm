#!/usr/bin/env python3
import sys
from barelm import BareLM

def main():
    if len(sys.argv) < 3:
        print("Usage: python example.py <model.bin> <prompt>")
        return

    model_path = sys.argv[1]
    prompt = sys.argv[2]

    engine = BareLM(model_path)
    print(f"Prompt: {prompt}\nResponse: ", end="", flush=True)

    for chunk in engine.generate_stream(prompt, temperature=0.7, max_tokens=128):
        print(chunk, end="", flush=True)
    print()

if __name__ == "__main__":
    main()