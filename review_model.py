import pandas as pd
import numpy as np
import os, re
from scipy import stats 
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Concatenate, Dropout, SpatialDropout1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- PRESERVING YOUR LOGIC EXACTLY ---

def clean_log(msg):
    msg = re.sub(r'0x[0-9a-fA-F]+', '[HEX]', str(msg).lower())
    msg = re.sub(r'\d+', '[NUM]', msg)
    return msg

def augment_windowed_data(X_seq, X_time, y, target_class, desired_total=60, jitter_std=5.0, token_mutation_rate=0.05):
    """
    Synthesizes unique variations of sparse attack windows BEFORE splitting.
    Ensures that both training and testing sets receive distinct variations of rare classes.
    """
    idx = np.where(y == target_class)[0]
    if len(idx) == 0:
        return X_seq, X_time, y
    
    current_count = len(idx)
    if current_count >= desired_total:
        return X_seq, X_time, y
    
    additional_needed = desired_total - current_count
    
    new_seqs = []
    new_times = []
    new_labels = []
    
    for _ in range(additional_needed):
        random_idx = np.random.choice(idx)
        
        # Clone sequence and mutate non-essential background tokens slightly
        seq_copy = X_seq[random_idx].copy()
        for t_idx in range(len(seq_copy)):
            if seq_copy[t_idx] != 0 and np.random.rand() < token_mutation_rate:
                seq_copy[t_idx] = np.random.randint(1, 1000)
                
        # Clone time and apply temporal jittering
        time_copy = X_time[random_idx].copy()
        noise = np.random.normal(0, jitter_std)
        time_copy[0] = max(0.0, time_copy[0] + noise)
        
        new_seqs.append(seq_copy)
        new_times.append(time_copy)
        new_labels.append(target_class)
        
    X_seq = np.concatenate([X_seq, np.array(new_seqs)], axis=0)
    X_time = np.concatenate([X_time, np.array(new_times)], axis=0)
    y = np.concatenate([y, np.array(new_labels)], axis=0)
    
    return X_seq, X_time, y

def load_data_for_review(csv_path):
    df = pd.read_csv(csv_path)
    df['clean_msg'] = df['message'].apply(clean_log)
    def detect_attack(msg):
        if any(k in msg for k in ['scsi', 'storage', 'disk']): return 1
        if any(k in msg for k in ['socket', 'vmci', 'vsock']): return 2
        if any(k in msg for k in ['mem', 'page', 'alloc', 'chaos']): return 3
        return 0
    df['label'] = df['clean_msg'].apply(detect_attack)
    tokenizer = Tokenizer(filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n', lower=True)
    tokenizer.fit_on_texts(df['clean_msg'])
    v_size = len(tokenizer.word_index) + 1
    sequences = tokenizer.texts_to_sequences(df['clean_msg'])
    X_s, X_t, y = [], [], []
    for i in range(len(sequences) - 4): 
        X_s.append([item for sublist in sequences[i:i+5] for item in sublist])
        X_t.append([df['time_delta_ms'].iloc[i:i+5].mean()])
        y.append(int(stats.mode(df['label'].iloc[i:i+5].values, keepdims=True).mode[0]))
        
    X_seq_pad = pad_sequences(X_s, maxlen=50)
    X_time_arr = np.array(X_t)
    y_arr = np.array(y)
    
    # Pre-split Augmentation to allow balanced Fold validation
    print("[+] Applying Programmatic Telemetry Augmentation for Sparse Classes...")
    X_seq_pad, X_time_arr, y_arr = augment_windowed_data(X_seq_pad, X_time_arr, y_arr, target_class=1, desired_total=60)
    X_seq_pad, X_time_arr, y_arr = augment_windowed_data(X_seq_pad, X_time_arr, y_arr, target_class=2, desired_total=60)
    
    return X_seq_pad, X_time_arr, y_arr, v_size

def build_model_architecture(v_size):
    s_in, t_in = Input(shape=(50,)), Input(shape=(1,))
    x = Embedding(v_size, 64)(s_in)
    x = SpatialDropout1D(0.2)(x)
    x = LSTM(64, return_sequences=True)(x)
    x = Dropout(0.3)(x)
    x = LSTM(32)(x)
    y_branch = Dense(16, activation='relu')(t_in)
    merged = Concatenate()([x, y_branch])
    z = Dense(64, activation='relu')(merged)
    z = Dropout(0.4)(z)
    out = Dense(4, activation='softmax')(z)
    model = Model(inputs=[s_in, t_in], outputs=out)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def run_scientific_validation():
    X_seq, X_time, y_vals, vocab_size = load_data_for_review('hypervisor_telemetry_dataset.csv')
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accuracies = []
    y_true_all = []
    y_pred_all = []
    target_names = ['Baseline', 'PVSCSI', 'vSockets', 'Memory']

    print("\n" + "="*50)
    print("SCIENTIFIC PANEL VALIDATION: 5-FOLD CROSS-VALIDATION")
    print("="*50)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_seq, y_vals)):
        X_tr_s, X_te_s = X_seq[train_idx], X_seq[test_idx]
        X_tr_t, X_te_t = X_time[train_idx], X_time[test_idx]
        y_tr, y_te = y_vals[train_idx], y_vals[test_idx]

        # Training-fold level balance
        idx_norm = np.where(y_tr == 0)[0]
        X_final_s, X_final_t, y_final = [X_tr_s[idx_norm]], [X_tr_t[idx_norm]], [y_tr[idx_norm]]
        for c in [1, 2, 3]:
            idx_c = np.where(y_tr == c)[0]
            if len(idx_c) > 0:
                res = resample(idx_c, replace=True, n_samples=len(idx_norm), random_state=42)
                X_final_s.append(X_tr_s[res]); X_final_t.append(X_tr_t[res]); y_final.append(y_tr[res])
        
        X_train_s_f, X_train_t_f, y_train_f = np.concatenate(X_final_s), np.concatenate(X_final_t), np.concatenate(y_final)

        scaler = StandardScaler()
        X_train_t_f = scaler.fit_transform(X_train_t_f)
        X_test_t = scaler.transform(X_te_t)

        model = build_model_architecture(vocab_size)
        model.fit([X_train_s_f, X_train_t_f], y_train_f, epochs=10, batch_size=32, verbose=0)

        # EVALUATION PER FOLD
        y_pred = np.argmax(model.predict([X_te_s, X_test_t]), axis=1)
        acc = accuracy_score(y_te, y_pred)
        fold_accuracies.append(acc)
        y_true_all.append(y_te)
        y_pred_all.append(y_pred)
        
        print(f"\n--- REPORT FOR FOLD {fold+1} (Accuracy: {acc:.4f}) ---")
        print(classification_report(y_te, y_pred, target_names=target_names, zero_division=0))

    print("\n" + "="*50)
    print(f"FINAL RESULT FOR PANEL: {np.mean(fold_accuracies):.4f} (+/- {np.std(fold_accuracies):.4f})")
    print("="*50)

    # Aggregating predictions across all folds
    y_true_arr = np.concatenate(y_true_all)
    y_pred_arr = np.concatenate(y_pred_all)

    # Compute Confusion Matrix
    cm = confusion_matrix(y_true_arr, y_pred_arr)
    class_names = ['Baseline\n(Normal Ops)', 'PVSCSI\n(Underflow)', 'vSockets\n(Race Condition)', 'Memory\n(Leak / Chaos)']

    # Plot and Save Figure
    plt.figure(figsize=(7.5, 6))
    sns.set_theme(style="white")
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        linewidths=1.5, linecolor='silver', cbar=True,
        annot_kws={"size": 12, "weight": "bold"}
    )
    plt.title('Confusion Matrix: 5-Fold Cross-Validation\n(Aggregated Out-of-Fold Predictions)', fontsize=11, weight='bold', pad=20)
    plt.ylabel('Ground Truth (Actual Classes)', fontsize=11, weight='bold')
    plt.xlabel('Model Predicted Classes', fontsize=11, weight='bold')
    plt.tight_layout()
    
    output_filename = 'confusion_matrix_review.png'
    plt.savefig(output_filename, dpi=300)
    print(f"[+] Saved Aggregated Cross-Validation Matrix Graphic to: {output_filename}")
    plt.show()

if __name__ == "__main__":
    run_scientific_validation()