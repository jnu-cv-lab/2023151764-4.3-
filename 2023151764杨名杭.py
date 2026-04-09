import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct

# 生成测试信号
original_signal = np.array([10, 12, 15, 60, 65, 20, 18, 16], dtype=float)
signal_length = len(original_signal)
n = np.arange(signal_length)

print(f"原始信号序列: {original_signal}")

# 计算DFT
dft_coeffs = np.fft.fft(original_signal)
dft_magnitude = np.abs(dft_coeffs)
dft_power = dft_magnitude ** 2

# 计算DCT
dct_coeffs = dct(original_signal, type=2, norm='ortho')
dct_power = dct_coeffs ** 2

# 计算能量集中度
M = 3
total_energy_dft = np.sum(dft_power)
total_energy_dct = np.sum(dct_power)
energy_ratio_dft = np.sum(dft_power[:M]) / total_energy_dft
energy_ratio_dct = np.sum(dct_power[:M]) / total_energy_dct

print(f"\n前{M}个低频系数包含的能量比例:")
print(f"  DFT: {energy_ratio_dft:.4f} ({energy_ratio_dft*100:.2f}%)")
print(f"  DCT: {energy_ratio_dct:.4f} ({energy_ratio_dct*100:.2f}%)")

# 创建图形
plt.figure(figsize=(12, 10))

# 1. 原始信号
plt.subplot(3, 2, 1)
plt.stem(n, original_signal, linefmt='C0-', markerfmt='C0o', basefmt="C0-")
plt.title('1. 原始信号 (测试对象)')
plt.xlabel('采样点 n')
plt.ylabel('幅值')
plt.grid(True, alpha=0.3)

# 2. DFT周期延拓示意图
periodic_extended = np.concatenate([original_signal, original_signal, original_signal])
periodic_x = np.arange(-signal_length, 2*signal_length)
plt.subplot(3, 2, 3)
plt.stem(periodic_x, periodic_extended, linefmt='C1-', markerfmt='C1o', basefmt="C1-")
plt.axvspan(0, signal_length, alpha=0.2, color='orange', label='主值区间')
plt.title('2. DFT隐含延拓: 周期延拓')
plt.xlabel('扩展后的序列索引')
plt.ylabel('幅值')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xlim(-signal_length-1, 2*signal_length+1)

# 3. DCT偶对称延拓示意图
padded = np.pad(original_signal, (0, 1), 'constant', constant_values=(0, 0))
dct_extended_full = np.concatenate([original_signal, padded[-2::-1]])
dct_extended_x = np.arange(-signal_length + 1, signal_length + 1)
plt.subplot(3, 2, 4)
plt.stem(dct_extended_x, dct_extended_full, linefmt='C2-', markerfmt='C2o', basefmt="C2-")
plt.axvspan(0, signal_length, alpha=0.2, color='green', label='原信号(右半)')
plt.axvline(x=-0.5, color='red', linestyle='--', linewidth=0.8, label='对称轴 (n=-0.5)')
plt.axvline(x=signal_length-0.5, color='purple', linestyle='--', linewidth=0.8, label='对称轴 (n=N-0.5)')
plt.title('3. DCT-II隐含延拓: 偶对称延拓')
plt.xlabel('扩展后的序列索引')
plt.ylabel('幅值')
plt.grid(True, alpha=0.3)
plt.legend(fontsize='small')
plt.xlim(-signal_length, signal_length+1)

# 4. DFT系数幅度谱
plt.subplot(3, 2, 5)
freq_bins = np.arange(signal_length)
plt.stem(freq_bins[:signal_length//2 + 1], dft_magnitude[:signal_length//2 + 1], 
         linefmt='C3-', markerfmt='C3o', basefmt="C3-")
plt.title('4. DFT系数幅度谱 (0~π)')
plt.xlabel('频率索引 k')
plt.ylabel('|X[k]|')
plt.grid(True, alpha=0.3)

# 5. DCT系数
plt.subplot(3, 2, 6)
dct_freq_bins = np.arange(signal_length)
plt.stem(dct_freq_bins, np.abs(dct_coeffs), linefmt='C4-', markerfmt='C4o', basefmt="C4-")
plt.title('5. DCT系数 (绝对值)')
plt.xlabel('频率索引 k')
plt.ylabel('|C[k]|')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('dft_dct_comparison_result.png', dpi=300)
print(f"\n对比图已保存为 'dft_dct_comparison_result.png'")

# 显示结果
plt.show()
