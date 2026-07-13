# Multi-Modal LSTM-Based Detection of Hypervisor Escape Attacks Using VMX Telemetry and Temporal Behavioral Analysis

This repository contains the official framework implementation for a Multi-Modal Long Short-Term Memory (MM-LSTM) deep learning network designed to detect stealthy hypervisor escape attacks at Ring 0. By fusing asynchronous VMX log telemetry semantics with precise temporal inter-arrival execution patterns, the framework bridges the critical host-level visibility gap, accurately identifying low-level hardware-exploit primitives.

---

## 1. Introduction & The "Visibility Gap" Problem

Virtualization serves as the foundation of modern cloud-native infrastructures, where Type-1 and Type-2 Virtual Machine Monitors (hypervisors) isolate guest workloads directly at the hardware privilege layer (Ring 0 / Root Mode) using hardware extensions like Intel VT-x or AMD-V. 

### The Core Vulnerability
Traditional host-based security solutions—such as Antivirus software, Endpoint Detection and Response (EDR) agents, and Intrusion Detection Systems (IDS)—typically operate entirely within the guest operating system (Ring 3 / User Mode or Ring 1 / Kernel Mode). This creates a severe **Visibility Gap**. If an attacker executes a sophisticated guest-to-host exploit that targets low-level hardware virtualization interfaces (like Extended Page Tables (EPT), Nested Page Tables (NPT), or para-virtualized I/O drivers), the internal operations within the host remain completely invisible to guest-level security agents.

### Limitations of Static Anomaly Detection
Prior log-based intrusion detection methods rely heavily on static frequency models, such as TF-IDF combined with Random Forests or Isolation Forests. These baselines analyze log messages as independent events, assuming that an intrusion will produce distinct, anomalous words or high-frequency error streams. 

However, advanced stealth exploits deliberately craft their execution sequences to use legitimate system vocabulary and maintain a low telemetry profile to bypass Low Fragmentation Heap (LFH) randomizations. As a result, static methods suffer from near-zero variance and fail completely against time-distributed exploits. The framework presented here addresses this issue by analyzing hypervisor telemetry as a **time-series classification narrative**, capturing the order-dependent structural context between events.

---

## 2. Threat Modeling & Attack Primitives

The system is evaluated against three distinct stealth logic attack primitives injected into a controlled environment running **VMware ESXi 6.5.0 (Build 4564106)**:

| Attack Vector | Vulnerability Type | Execution & Telemetry Signature |
| :--- | :--- | :--- |
| **PVSCSI Heap Overflow** *(Attack 1)* | Arithmetic Underflow | Exploits malformed Scatter-Gather (S/G) descriptor lists containing >1,024 entries (targeting the CVE-2025-41238 reallocation boundary). The 0xFFFFFFFF underflow variant triggers no immediate hypervisor crash and generates routine vocabulary, but introduces a subtle processing delay during sparse memory mapping. |
| **vSocket Race Condition** *(Attack 2)* | Inter-Process Communication | Rapidly cycles VMCI socket open/close events to target race condition windows within the hypervisor's lock handling mechanisms. Because VMware enforces strict log-suppression policies for high-frequency vSocket events, this attack generates near-zero log footprints, resulting in severe data scarcity. |
| **Memory Chaos** *(Attack 3)* | Resource Exhaustion | Enforces controlled, continuous invocation of the hypervisor balloon driver's maximum inflation sequence coupled with large allocation cycles. This stresses physical memory management, forcing heap fragmentation and progressive processing latencies. |
| **Baseline Operations** *(Normal)* | Benign Workloads | Standard virtual machine operations including routine guest provisioning, live snapshot creation, standard storage I/O routing, and USB device enumeration. |

---

## 3. Data Preprocessing & Balancing Pipeline

The raw telemetry parsed from the `vmware.log` stream exhibits extreme real-world class imbalance due to the scarcity of successful exploit executions:
* **Baseline:** 2,345 sequences
* **Memory Chaos:** 377 sequences
* **PVSCSI Overflow:** 47 sequences
* **vSocket Race:** 4 sequences

To construct a mathematically robust model without compromising evaluation integrity, the pipeline implements a rigorous four-stage heuristic engineering process:
### The Two-Stage Synthetic Bootstrapping Strategy
1. **Stage 1 (Pre-Split Generalization):** Splitting 4 raw vSocket sequences into an 80/20 stratified ratio would result in less than a single instance in the evaluation set. To prevent statistical invalidity, the sparsest minority classes are expanded to a minimum threshold of 60 sequences using bootstrap resampling. To ensure uniqueness, a **5% token mutation rate** is applied to non-essential background log tokens, and a **Gaussian temporal jitter** is injected into the time-delta stream.
2. **Stage 2 (Post-Split Stratified Training Balance):** Within the cross-validation training fold, minority instances are upsampled with replacement until they match the majority class (`Baseline` count of 2,345). An additional temporal noise factor (mean = 1.0, standard deviation = 0.15) prevents the model from memorizing exact duplicate timestamps. 

---

## 4. Multi-Modal Network Architecture

The framework handles heterogeneous telemetry using two parallel specialized processing streams that feed into a single unified classification head:

### A. The Semantic Stream ("What" Branch)
Processes the contextual narrative of the system events. It ingests the tokenized N-gram windows (N=5) representing sequential logs.
* **Embedding Layer:** Maps the vocabulary index space into a dense, high-dimensional vector space (64 dimensions).
* **Spatial Dropout 1D (0.2):** Drops entire feature dimensions across the sequence to prevent overfitting to repetitive telemetry noise.
* **Stacked LSTMs (64 -> 32):** Captures unidirectional sequence context, enabling the model to realize that an event is anomalous solely based on what preceded it.

### B. The Temporal Stream ("When" Branch)
Tracks execution velocity anomalies. It extracts the inter-event latency variations (Delta-t in milliseconds) between adjacent log sequences.
* **Standard Scaling:** Normalizes raw time deltas to guard against high-frequency variances.
* **Dense Projection Branch (16 units, ReLU):** Embeds the standardized float value into a feature structure that aligns with the semantic branch output.

### C. Defensive Fusion & Classification
The latent vectors from both branches are concatenated. This performs a cross-modal consistency check: for normal operations, log semantics and timing complement one another. During a stealth attack (e.g., PVSCSI underflow), the semantic branch views the vocabulary as completely normal, but the temporal branch flags an anomalous rhythm. The fused vector passes through a dense layer (64 units, ReLU) with Dropout (0.4) and a final Softmax layer to predict the four target classes.

```text
Input 1: Tokenized Logs (Shape: 50)  ──> Embedding (64) ──> SpatialDropout1D (0.2) ──> LSTM (64) ──> LSTM (32) ──┐
                                                                                                                   ├──> [Concatenate] ──> Dense (64, ReLU) ──> Dropout (0.4) ──> Softmax Out (4)
Input 2: Time Deltas (Shape: 1)     ──> StandardScaler ───────────────────────────────> Dense (16, ReLU) ────────┘
