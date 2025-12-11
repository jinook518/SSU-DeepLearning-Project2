import matplotlib.pyplot as plt

epochs = range(1, 21)
loss = [21.87, 19.34, 18.61, 18.66, 19.24, 22.09, 25.74, 25.33, 27.68, 28.57, 31.67, 34.10, 38.13, 39.98, 42.21, 43.25, 44.00, 44.97, 45.91, 48.06]
acc = [0.735, 0.735, 0.735, 0.735, 0.750, 0.750, 0.824, 0.824, 0.809, 0.824, 0.838, 0.824, 0.853, 0.868, 0.853, 0.853, 0.838, 0.809, 0.838, 0.824]

fig, ax1 = plt.subplots(figsize=(10, 6))

# Loss 그래프 (빨강)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color='tab:red')
ax1.plot(epochs, loss, color='tab:red', marker='o', label='Train Loss')
ax1.tick_params(axis='y', labelcolor='tab:red')

# Accuracy 그래프 (파랑, 보조축 사용)
ax2 = ax1.twinx()
ax2.set_ylabel('Accuracy', color='tab:blue')
ax2.plot(epochs, acc, color='tab:blue', marker='s', label='Dev Accuracy')
ax2.tick_params(axis='y', labelcolor='tab:blue')
ax2.set_ylim(0.5, 1.0) # 정확도 범위 보기 좋게 조정

plt.title('Training Loss & Validation Accuracy')
fig.tight_layout()
plt.savefig('result_graph.png')
plt.show()