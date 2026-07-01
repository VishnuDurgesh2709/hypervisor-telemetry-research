import matplotlib.pyplot as plt

print("Starting LSTM Training...")
history = model.fit(
    [X_seq_train, X_time_train], y_train,
    validation_data=([X_seq_test, X_time_test], y_test),
    epochs=15,
    batch_size=128
)

# Evaluate the model
test_loss, test_acc = model.evaluate([X_seq_test, X_time_test], y_test)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# Plotting the training curve for your research paper
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('LSTM Model Accuracy: Detecting Masked Hypervisor Abuse')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.savefig('lstm_accuracy_curve.png')
plt.show()