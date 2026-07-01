import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Concatenate, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- PHASE 1: SURGICAL LABELLING ---

def load_and_preprocess_data(csv_path):
    print(f"[+] Loading raw telemetry from {csv_path}...")
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    start_time = df['timestamp'].iloc[0]

    # KEYWORD DICTIONARY: Targeted "Ground Truth" markers
    keywords = {
        1: ['pvscsi', 'scsi', 'adapter', 'ring', 'slot', 'sg'],
        2: ['socket', 'vmci', 'connection', 'vsocket', 'comm', 'port'],
        3: ['mem', 'page', 'fault', 'balloon', 'numa', 'stress', 'alloc']
    }

    def assign_surgical_label(row):
        msg = str(row['message']).lower()
        elapsed_mins = (row['timestamp'] - start_time).total_seconds() / 60.0
        
        # Check Time Windows AND Keywords
        if 5.0 <= elapsed_mins < 10.0:
            if any(k in msg for k in keywords[1]): return 1
        elif 15.0 <= elapsed_mins < 20.0:
            if any(k in msg for k in keywords[2]): return 2
        elif 20.0 <= elapsed_mins < 25.0:
            if any(k in msg for k in keywords[3]): return 3
        
        return 0 # Default to Baseline (Normal)

    print("[+] Applying Surgical Labelling (Time + Keyword Verification)...")
    df['label'] = df.apply(assign_surgical_label, axis=1)

    # Check findings
    print(f"[!] Surgical Label Distribution:\n{df['label'].value_counts()}")

    # --- PHASE 2: WINDOWING ---
    N_GRAM_SIZE = 3
    tokenizer = Tokenizer(filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n', lower=True)
    tokenizer.fit_on_texts(df['message'])
    vocab_size = len(tokenizer.word_index) + 1
    sequences = tokenizer.texts_to_sequences(df['message'])

    X_seq, X_time, y = [], [], []
    
    for i in range(len(sequences) - N_GRAM_SIZE + 1):
        seq = [item for sublist in sequences[i:i+N_GRAM_SIZE] for item in sublist]
        avg_time = df['time_delta_ms'].iloc[i:i+N_GRAM_SIZE].mean()
        
        # Modal Label: Most frequent label in the 3-log window
        window_labels = df['label'].iloc[i:i+N_GRAM_SIZE].values
        modal_label = int(stats.mode(window_labels, keepdims=True).mode[0])
        
        X_seq.append(seq)
        X_time.append([avg_time])
        y.append(modal_label)

    # Pad sequences
    max_seq_length = max([len(seq) for seq in X_seq])
    X_seq_padded = pad_sequences(X_seq, maxlen=max_seq_length, padding='pre')
    X_time = np.array(X_time)
    y = np.array(y)

    # --- PHASE 3: SYNTHETIC BALANCING ---
    # This prevents "Support: 1" and the 0-Recall problem
    print("[+] Balancing dataset (Oversampling attacks)...")
    unique, counts = np.unique(y, return_counts=True)
    max_count = max(counts)
    
    new_X_seq, new_X_time, new_y = [], [], []
    for cls in unique:
        idx = np.where(y == cls)[0]
        # Duplicate attack windows until they match the Baseline count
        resampled_idx = np.random.choice(idx, size=max_count, replace=True)
        new_X_seq.append(X_seq_padded[resampled_idx])
        new_X_time.append(X_time[resampled_idx])
        new_y.append(y[resampled_idx])

    X_seq_final = np.vstack(new_X_seq)
    X_time_final = np.vstack(new_X_time)
    y_final = np.concatenate(new_y)

    # Final scaling and split
    scaler = StandardScaler()
    X_time_scaled = scaler.fit_transform(X_time_final)

    return train_test_split(X_seq_final, X_time_scaled, y_final, test_size=0.2, random_state=42, stratify=y_final) + (vocab_size, max_seq_length, tokenizer)

# --- PHASE 4: REFINED ARCHITECTURE ---

def build_and_train():
    CSV_FILE = 'hypervisor_telemetry_dataset.csv'
    (X_train_s, X_test_s, X_train_t, X_test_t, y_train, y_test, 
     vocab_size, max_length, tokenizer) = load_and_preprocess_data(CSV_FILE)

    seq_in = Input(shape=(max_length,))
    emb = Embedding(input_dim=vocab_size, output_dim=64)(seq_in)
    lstm_out = LSTM(64)(emb)
    
    time_in = Input(shape=(1,))
    time_dense = Dense(16, activation='relu')(time_in)
    
    merged = Concatenate()([lstm_out, time_dense])
    d1 = Dense(32, activation='relu')(merged)
    dropout = Dropout(0.3)(d1) # Increased dropout for better generalization
    out = Dense(4, activation='softmax')(dropout)
    
    model = Model(inputs=[seq_in, time_in], outputs=out)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print(f"\n[+] Balanced Training Set Size: {len(y_train)} samples")
    model.fit([X_train_s, X_train_t], y_train, 
              validation_data=([X_test_s, X_test_t], y_test), 
              epochs=10, batch_size=32)
    
    # Save the polished assets
    model.save('anomaly_lstm_model.keras')
    with open('tokenizer.json', 'w') as f: f.write(tokenizer.to_json())
    print("\n[+] SUCCESS: Balanced Model saved.")

if __name__ == "__main__":
    build_and_train()