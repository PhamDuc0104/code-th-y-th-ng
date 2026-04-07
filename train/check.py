import numpy as np

data = np.load("labels.npy", allow_pickle=True)

print("Shape:", data.shape)
print("Dtype:", data.dtype)
print("\nVí dụ phần tử đầu tiên:")
print(data[0])