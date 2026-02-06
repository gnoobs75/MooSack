import torch
import gc

gc.collect()
torch.cuda.empty_cache()

print("GPU memory cleared")
print(f"VRAM allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
print(f"VRAM reserved: {torch.cuda.memory_reserved()/1024**3:.2f} GB")
