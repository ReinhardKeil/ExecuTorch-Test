# Input report: Faces

- input: `model/face/Faces.pt2`
- input type: `.pt2`
- execution: `CPU with Ethos-U acceleration`
- parameters: `{}`
- optimization: `default`
- CMSIS-NN required: `no`
- methods: `detect, embed`

## Required ExecuTorch version

- pack: PyTorch::ExecuTorch@1.6.0

## CPU fallback operators

- `quantized_decomposed::dequantize_per_tensor.out`
- `quantized_decomposed::quantize_per_tensor.out`

## Vela report

- accelerator: `ethos-u85-256`
- system config: `Ethos_U85_SYS_DRAM_Mid`
- memory mode: `Shared_Sram`

```text
Network summary for out
Accelerator configuration               Ethos_U85_256
System configuration             Ethos_U85_SYS_DRAM_Mid
Memory mode                               Shared_Sram
Accelerator clock                                1000 MHz
Design peak SRAM bandwidth                      29.80 GB/s
Design peak DRAM bandwidth                      11.18 GB/s

Total SRAM used                                488.31 KiB
Total DRAM used                               2440.36 KiB

CPU operators = 0 (0.0%)
NPU operators = 188 (100.0%)

Average SRAM bandwidth                           6.55 GB/s
Input   SRAM bandwidth                          12.65 MB/batch
Weight  SRAM bandwidth                           6.78 MB/batch
Output  SRAM bandwidth                           5.53 MB/batch
Total   SRAM bandwidth                          25.45 MB/batch
Total   SRAM bandwidth            per input     25.45 MB/inference (batch size 1)

Average DRAM bandwidth                           0.63 GB/s
Input   DRAM bandwidth                           0.00 MB/batch
Weight  DRAM bandwidth                           2.41 MB/batch
Output  DRAM bandwidth                           0.00 MB/batch
Total   DRAM bandwidth                           2.45 MB/batch
Total   DRAM bandwidth            per input      2.45 MB/inference (batch size 1)

Neural network macs                         451304064 MACs/batch


Network summary for out
Accelerator configuration               Ethos_U85_256
System configuration             Ethos_U85_SYS_DRAM_Mid
Memory mode                               Shared_Sram
Accelerator clock                                1000 MHz
Design peak SRAM bandwidth                      29.80 GB/s
Design peak DRAM bandwidth                      11.18 GB/s

Total SRAM used                                599.17 KiB
Total DRAM used                               1003.03 KiB

CPU operators = 0 (0.0%)
NPU operators = 51 (100.0%)

Average SRAM bandwidth                           9.37 GB/s
Input   SRAM bandwidth                           7.80 MB/batch
Weight  SRAM bandwidth                           5.57 MB/batch
Output  SRAM bandwidth                           2.90 MB/batch
Total   SRAM bandwidth                          16.80 MB/batch
Total   SRAM bandwidth            per input     16.80 MB/inference (batch size 1)

Average DRAM bandwidth                           0.55 GB/s
Input   DRAM bandwidth                           0.00 MB/batch
Weight  DRAM bandwidth                           0.96 MB/batch
Output  DRAM bandwidth                           0.00 MB/batch
Total   DRAM bandwidth                           0.98 MB/batch
Total   DRAM bandwidth            per input      0.98 MB/inference (batch size 1)

Neural network macs                         233810432 MACs/batch
```
