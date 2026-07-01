from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Concatenate, Dropout

def build_multiclass_lstm(vocab_size, max_seq_length, num_classes=4):
    """
    Dual-branch LSTM to classify hypervisor behavioral anomalies.
    """
    # Branch 1: Semantic Sequence (What the hypervisor is doing)
    seq_input = Input(shape=(max_seq_length,), name='ngram_sequence_input')
    x_seq = Embedding(input_dim=vocab_size, output_dim=64, input_length=max_seq_length)(seq_input)
    x_seq = LSTM(64, return_sequences=False)(x_seq)
    x_seq = Dropout(0.2)(x_seq)
    
    # Branch 2: Temporal Footprint (How long it took to do it)
    time_input = Input(shape=(1,), name='temporal_jitter_input')
    x_time = Dense(16, activation='relu')(time_input)
    
    # Merge the "Syntax" with the "Physical Reality"
    merged = Concatenate()([x_seq, x_time])
    
    # Deep learning layers to find the patterns
    dense_1 = Dense(32, activation='relu')(merged)
    dense_1 = Dropout(0.2)(dense_1)
    
    # Output Layer (4 Classes)
    output = Dense(num_classes, activation='softmax', name='attack_classification')(dense_1)
    
    model = Model(inputs=[seq_input, time_input], outputs=output)
    model.compile(optimizer='adam', 
                  loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    
    return model

# Initialize the model
model = build_multiclass_lstm(vocab_size, max_seq_length)
model.summary()