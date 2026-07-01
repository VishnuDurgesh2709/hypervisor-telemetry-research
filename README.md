# Multi-Modal LSTM-Based Detection of Hypervisor Escape Attacks

A deep learning framework for detecting stealthy hypervisor escape attacks using VMware VMX telemetry logs and temporal behavioral analysis.

## Overview

Hypervisors serve as the trust anchor of modern virtualization platforms. Traditional security controls such as Antivirus, EDR, and IDS operate inside guest virtual machines and lack visibility into hypervisor-level activity.

This project proposes a Multi-Modal Long Short-Term Memory (MM-LSTM) architecture that analyzes:

- Semantic behavior extracted from VMX telemetry logs
- Temporal behavior extracted from inter-event timing patterns

The framework is designed to identify stealthy hypervisor escape techniques that are often invisible to traditional frequency-based detection systems.

---

## Research Motivation

Modern hypervisor attacks frequently avoid detection by:

- Blending into normal VM operations
- Exploiting timing-sensitive race conditions
- Generating minimal telemetry artifacts
- Avoiding crashes or obvious indicators

Traditional approaches such as:

- Signature-based detection
- TF-IDF analysis
- Isolation Forest anomaly detection

treat log events independently and fail to model attack behavior as a sequence.

This research reframes hypervisor intrusion detection as a temporal sequence classification problem. :contentReference[oaicite:0]{index=0}

---

## Attack Scenarios Studied

### 1. PVSCSI Heap Overflow

Based on VMware PVSCSI controller vulnerabilities involving malformed Scatter-Gather descriptors.

Characteristics:

- Heap corruption
- Sparse telemetry
- Delayed execution anomalies

### 2. vSocket Race Condition

VMCI/vSocket race condition attacks targeting hypervisor IPC mechanisms.

Characteristics:

- Timing-dependent exploitation
- Near-zero telemetry generation
- Extremely difficult to detect using traditional methods

### 3. Memory Chaos Attack

Controlled memory pressure and balloon-driver abuse designed to stress hypervisor memory management.

Characteristics:

- Resource exhaustion
- Heap fragmentation pressure
- Latency drift patterns

These attack classes were collected through controlled experimental sessions on VMware ESXi 6.5. :contentReference[oaicite:1]{index=1}

---

## Dataset Pipeline

### Phase 1 – Data Collection

Telemetry source:

- VMware ESXi 6.5 VMX logs

Data collected from:

- Normal VM activity
- PVSCSI exploit execution
- vSocket race-condition activity
- Memory-chaos scenarios

### Phase 2 – Preprocessing

The preprocessing pipeline performs:

- Timestamp removal
- PID removal
- Memory address normalization
- Behavioral scrubbing
- Chronological N-Gram generation (N=5)

Each sequence is serialized as:
[Event Sequence | Time Delta Stream | Label]
